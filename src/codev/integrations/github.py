"""GitHub REST API v3 client: idempotent PR upsert, slash commands, review threads, actor auth."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Literal

import httpx

from codev.security.citadel import Citadel


class GitHubError(RuntimeError):
    """Raised when a GitHub API operation fails."""


CommandAction = Literal["run", "approve", "revise", "fix"]


@dataclass(slots=True)
class SlashCommandEvent:
    prefix: str
    action: CommandAction
    ticket_key: str | None = None
    notes: str = ""


@dataclass(slots=True)
class PullRequestInfo:
    number: int
    html_url: str
    head_branch: str
    base_branch: str
    state: str
    created: bool = True


@dataclass(slots=True)
class ReviewComment:
    id: int
    author: str
    body: str
    path: str = ""
    line: int | None = None


TICKET_KEY_RE = re.compile(r"\b([A-Z][A-Z0-9_]{1,15}-\d+)\b")


def parse_slash_command(
    comment_body: str,
    prefixes: list[str] | None = None,
) -> SlashCommandEvent | None:
    """Parse PR/issue slash commands like '/factory run PROJ-123' or '/factory approve'."""
    allowed_prefixes = [p.strip().lower() for p in (prefixes or ["/factory", "/codev"])]
    for raw_line in (comment_body or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()
        for prefix in allowed_prefixes:
            if lower.startswith(prefix + " ") or lower == prefix:
                rest = line[len(prefix) :].strip()
                parts = rest.split(maxsplit=1)
                if not parts:
                    return None
                verb = parts[0].lower()
                arg_tail = parts[1].strip() if len(parts) > 1 else ""
                if verb not in {"run", "approve", "revise", "fix"}:
                    return None
                ticket_match = TICKET_KEY_RE.search(arg_tail)
                ticket_key = ticket_match.group(1) if ticket_match else None
                notes = arg_tail
                if ticket_key and verb in {"run", "approve"}:
                    notes = arg_tail.replace(ticket_key, "", 1).strip()
                return SlashCommandEvent(
                    prefix=prefix,
                    action=verb,  # type: ignore[arg-type]
                    ticket_key=ticket_key,
                    notes=notes,
                )
    return None


class GitHubClient:
    """GitHub REST API v3 client supporting idempotent PRs, permission checks, and review threads."""

    def __init__(
        self,
        *,
        token: str | None = None,
        api_base_url: str | None = None,
        citadel: Citadel | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.token = token if token is not None else os.environ.get("GITHUB_TOKEN", "")
        raw_base = api_base_url or os.environ.get("GITHUB_API_URL", "https://api.github.com")
        self.api_base_url = raw_base.rstrip("/")
        self.citadel = citadel or Citadel()
        self._external_client = http_client

    def _client(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        if not self.token:
            raise GitHubError("Missing GITHUB_TOKEN environment variable.")
        return httpx.Client(
            base_url=self.api_base_url,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=20.0,
        )

    def has_write_access(self, repo_full_name: str, username: str) -> bool:
        """Verify that a GitHub actor has write/maintain/admin collaborator access."""
        client = self._client()
        try:
            resp = client.get(f"/repos/{repo_full_name}/collaborators/{username}/permission")
            if resp.status_code >= 400:
                return False
            perm = str(resp.json().get("permission") or "").lower()
            return perm in {"admin", "maintain", "write"}
        finally:
            if self._external_client is None:
                client.close()

    def find_open_pr_for_branch(self, repo_full_name: str, head_branch: str) -> PullRequestInfo | None:
        """Look up an existing open PR for head_branch to guarantee idempotent re-runs."""
        owner = repo_full_name.split("/")[0]
        client = self._client()
        try:
            resp = client.get(
                f"/repos/{repo_full_name}/pulls",
                params={"state": "open", "head": f"{owner}:{head_branch}"},
            )
            if resp.status_code >= 400:
                raise GitHubError(f"Failed listing PRs for {repo_full_name}: HTTP {resp.status_code}")
            items = resp.json()
            if not items:
                return None
            pr = items[0]
            return PullRequestInfo(
                number=int(pr["number"]),
                html_url=str(pr["html_url"]),
                head_branch=str(pr["head"]["ref"]),
                base_branch=str(pr["base"]["ref"]),
                state=str(pr["state"]),
                created=False,
            )
        finally:
            if self._external_client is None:
                client.close()

    def upsert_pull_request(
        self,
        *,
        repo_full_name: str,
        head_branch: str,
        base_branch: str,
        title: str,
        body: str,
        draft: bool = False,
    ) -> PullRequestInfo:
        """Create a new pull request or update the existing one for head_branch (never merges)."""
        self.citadel.validate_branch(head_branch)
        safe_title = self.citadel.redact_text(title)
        safe_body = self.citadel.redact_text(body)

        existing = self.find_open_pr_for_branch(repo_full_name, head_branch)
        client = self._client()
        try:
            if existing is not None:
                resp = client.patch(
                    f"/repos/{repo_full_name}/pulls/{existing.number}",
                    json={"title": safe_title, "body": safe_body},
                )
                if resp.status_code >= 400:
                    raise GitHubError(
                        f"Failed updating PR #{existing.number}: HTTP {resp.status_code}"
                    )
                pr = resp.json()
                return PullRequestInfo(
                    number=int(pr["number"]),
                    html_url=str(pr["html_url"]),
                    head_branch=head_branch,
                    base_branch=base_branch,
                    state=str(pr.get("state", "open")),
                    created=False,
                )

            resp = client.post(
                f"/repos/{repo_full_name}/pulls",
                json={
                    "title": safe_title,
                    "body": safe_body,
                    "head": head_branch,
                    "base": base_branch,
                    "draft": draft,
                },
            )
            if resp.status_code == 422:
                repo_resp = client.get(f"/repos/{repo_full_name}")
                if repo_resp.status_code < 400:
                    actual_default = str(repo_resp.json().get("default_branch") or "")
                    if actual_default and actual_default != base_branch:
                        base_branch = actual_default
                        resp = client.post(
                            f"/repos/{repo_full_name}/pulls",
                            json={
                                "title": safe_title,
                                "body": safe_body,
                                "head": head_branch,
                                "base": base_branch,
                                "draft": draft,
                            },
                        )
            if resp.status_code >= 400:
                raise GitHubError(
                    f"Failed creating PR on {repo_full_name}: HTTP {resp.status_code} — {resp.text[:240]}"
                )
            pr = resp.json()
            return PullRequestInfo(
                number=int(pr["number"]),
                html_url=str(pr["html_url"]),
                head_branch=head_branch,
                base_branch=base_branch,
                state=str(pr.get("state", "open")),
                created=True,
            )
        finally:
            if self._external_client is None:
                client.close()

    def post_issue_comment(self, repo_full_name: str, issue_or_pr_number: int, body: str) -> int:
        """Post a comment on an issue or pull request."""
        safe_body = self.citadel.redact_text(body)
        client = self._client()
        try:
            resp = client.post(
                f"/repos/{repo_full_name}/issues/{issue_or_pr_number}/comments",
                json={"body": safe_body},
            )
            if resp.status_code >= 400:
                raise GitHubError(
                    f"Failed posting comment on #{issue_or_pr_number}: HTTP {resp.status_code}"
                )
            return int(resp.json().get("id") or 0)
        finally:
            if self._external_client is None:
                client.close()

    def fetch_pr_review_comments(self, repo_full_name: str, pr_number: int) -> list[ReviewComment]:
        """Fetch inline code review comments + general PR comments for '/factory fix'."""
        client = self._client()
        comments: list[ReviewComment] = []
        try:
            rev_resp = client.get(f"/repos/{repo_full_name}/pulls/{pr_number}/comments")
            if rev_resp.status_code < 400:
                for item in rev_resp.json():
                    comments.append(
                        ReviewComment(
                            id=int(item.get("id", 0)),
                            author=str(item.get("user", {}).get("login") or "unknown"),
                            body=str(item.get("body") or ""),
                            path=str(item.get("path") or ""),
                            line=item.get("line") or item.get("original_line"),
                        )
                    )
            iss_resp = client.get(f"/repos/{repo_full_name}/issues/{pr_number}/comments")
            if iss_resp.status_code < 400:
                for item in iss_resp.json():
                    comments.append(
                        ReviewComment(
                            id=int(item.get("id", 0)),
                            author=str(item.get("user", {}).get("login") or "unknown"),
                            body=str(item.get("body") or ""),
                        )
                    )
            return comments
        finally:
            if self._external_client is None:
                client.close()

    def reply_to_review_comment(
        self,
        repo_full_name: str,
        pr_number: int,
        comment_id: int,
        body: str,
    ) -> int:
        """Reply directly to an inline pull request review comment."""
        safe_body = self.citadel.redact_text(body)
        client = self._client()
        try:
            resp = client.post(
                f"/repos/{repo_full_name}/pulls/{pr_number}/comments/{comment_id}/replies",
                json={"body": safe_body},
            )
            if resp.status_code >= 400:
                raise GitHubError(
                    f"Failed replying to review comment {comment_id}: HTTP {resp.status_code}"
                )
            return int(resp.json().get("id") or 0)
        finally:
            if self._external_client is None:
                client.close()
