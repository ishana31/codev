"""Jira REST API v3/v2 client with Atlassian Document Format (ADF) conversion and Citadel redaction."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx

from codev.security.citadel import Citadel


class JiraError(RuntimeError):
    """Raised when a Jira API operation fails."""


@dataclass(slots=True)
class JiraComment:
    id: str
    author: str
    body: str
    created: str = ""


@dataclass(slots=True)
class JiraLinkedIssue:
    key: str
    summary: str
    relation: str
    status: str = ""


@dataclass(slots=True)
class JiraAttachment:
    filename: str
    mime_type: str
    size_bytes: int
    content_url: str = ""


@dataclass(slots=True)
class JiraTicket:
    key: str
    project_key: str
    summary: str
    description: str
    status: str
    issue_type: str = "Task"
    labels: list[str] = field(default_factory=list)
    components: list[str] = field(default_factory=list)
    comments: list[JiraComment] = field(default_factory=list)
    linked_issues: list[JiraLinkedIssue] = field(default_factory=list)
    attachments: list[JiraAttachment] = field(default_factory=list)
    url: str = ""


def adf_to_markdown(node: Any) -> str:
    """Recursively convert Atlassian Document Format (ADF) JSON or plain string to Markdown."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return "".join(adf_to_markdown(child) for child in node)
    if not isinstance(node, dict):
        return str(node)

    ntype = node.get("type", "")
    content = node.get("content", [])

    if ntype == "text":
        txt = str(node.get("text", ""))
        for mark in node.get("marks", []):
            mtype = mark.get("type")
            if mtype == "code":
                txt = f"`{txt}`"
            elif mtype == "strong":
                txt = f"**{txt}**"
            elif mtype == "em":
                txt = f"*{txt}*"
        return txt
    if ntype == "hardBreak":
        return "\n"
    if ntype == "paragraph":
        return adf_to_markdown(content) + "\n\n"
    if ntype == "heading":
        level = int(node.get("attrs", {}).get("level", 2))
        return f"{'#' * max(1, min(6, level))} {adf_to_markdown(content).strip()}\n\n"
    if ntype == "bulletList":
        items = [f"- {adf_to_markdown(li).strip()}" for li in content]
        return "\n".join(items) + "\n\n"
    if ntype == "orderedList":
        items = [f"{i}. {adf_to_markdown(li).strip()}" for i, li in enumerate(content, start=1)]
        return "\n".join(items) + "\n\n"
    if ntype == "listItem":
        return adf_to_markdown(content).strip()
    if ntype == "codeBlock":
        lang = node.get("attrs", {}).get("language", "")
        return f"```{lang}\n{adf_to_markdown(content).rstrip()}\n```\n\n"
    if ntype == "blockquote":
        inner = "\n".join(f"> {ln}" for ln in adf_to_markdown(content).strip().splitlines())
        return inner + "\n\n"

    return adf_to_markdown(content)


def markdown_to_adf(markdown_text: str) -> dict[str, Any]:
    """Convert plain/markdown text paragraphs into valid Jira Cloud v3 ADF document."""
    paragraphs: list[dict[str, Any]] = []
    for block in (markdown_text or "").strip().split("\n\n"):
        text_chunk = block.strip()
        if not text_chunk:
            continue
        paragraphs.append(
            {
                "type": "paragraph",
                "content": [{"type": "text", "text": text_chunk}],
            }
        )
    if not paragraphs:
        paragraphs.append({"type": "paragraph", "content": [{"type": "text", "text": "(empty)"}]})
    return {"type": "doc", "version": 1, "content": paragraphs}


def normalize_jira_base_url(raw_url: str) -> str:
    """Normalize a Jira URL (even if pasted from a browser board/issue link) to the API root."""
    cleaned = (raw_url or "").strip().strip("'\"")
    if not cleaned:
        return ""
    if "://" not in cleaned:
        cleaned = f"https://{cleaned}"
    parts = urlsplit(cleaned)
    scheme = parts.scheme or "https"
    netloc = parts.netloc
    if not netloc:
        return cleaned.rstrip("/")
    # Jira Cloud (*.atlassian.net) always serves REST APIs at the root origin
    if netloc.lower().endswith(".atlassian.net"):
        return f"{scheme}://{netloc}"
    path = parts.path.rstrip("/")
    for suffix_marker in ("/jira/software", "/browse/", "/projects/", "/secure/", "/rest/api"):
        idx = path.find(suffix_marker)
        if idx != -1:
            path = path[:idx]
            break
    return f"{scheme}://{netloc}{path}".rstrip("/")


class JiraClient:
    """Jira Cloud (v3) & Data Center (v2) HTTP client."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        email: str | None = None,
        api_token: str | None = None,
        api_version: int = 3,
        citadel: Citadel | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        raw_url = base_url if base_url is not None else os.environ.get("JIRA_BASE_URL", "")
        self.base_url = normalize_jira_base_url(raw_url)
        raw_email = email if email is not None else os.environ.get("JIRA_EMAIL", "")
        self.email = raw_email.strip().strip("'\"")
        raw_token = api_token if api_token is not None else os.environ.get("JIRA_API_TOKEN", "")
        self.api_token = raw_token.strip().strip("'\"")
        self.api_version = api_version
        self.citadel = citadel or Citadel()
        self._external_client = http_client

    def _client(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        if not self.base_url or not self.api_token:
            raise JiraError("Missing JIRA_BASE_URL or JIRA_API_TOKEN credentials.")
        if ".atlassian.net" in self.base_url.lower() and not self.email:
            raise JiraError(
                "JIRA_EMAIL is required in .env when connecting to Jira Cloud (*.atlassian.net)."
            )
        auth = (self.email, self.api_token) if self.email else None
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if not self.email:
            headers["Authorization"] = f"Bearer {self.api_token}"
        return httpx.Client(
            base_url=self.base_url,
            auth=auth,
            headers=headers,
            timeout=20.0,
            follow_redirects=True,
        )

    @staticmethod
    def _decode_json(resp: httpx.Response, context: str) -> dict[str, Any]:
        if resp.status_code >= 400:
            detail = ""
            try:
                err_json = resp.json()
                msgs = err_json.get("errorMessages") or []
                detail = "; ".join(str(m) for m in msgs) or str(err_json.get("message") or "")
            except ValueError:
                detail = resp.text[:160].strip()
            hint = ""
            if resp.status_code in {401, 403}:
                hint = " (Check JIRA_EMAIL and JIRA_API_TOKEN in .env)"
            elif resp.status_code == 404:
                hint = (
                    " (Issue not found or JIRA_EMAIL lacks access to this Jira project; "
                    "Jira Cloud returns 404 when unauthenticated!)"
                )
            raise JiraError(
                f"{context}: HTTP {resp.status_code}{f' — {detail}' if detail else ''}{hint}"
            )
        try:
            parsed = resp.json()
        except ValueError as exc:
            content_type = resp.headers.get("content-type", "unknown")
            raise JiraError(
                f"{context}: Jira returned non-JSON response (HTTP {resp.status_code}, "
                f"content-type='{content_type}', url='{resp.url}'). "
                "Verify JIRA_BASE_URL (e.g. https://your-site.atlassian.net), JIRA_EMAIL, and JIRA_API_TOKEN in .env."
            ) from exc
        if not isinstance(parsed, dict):
            raise JiraError(f"{context}: Unexpected JSON payload type {type(parsed).__name__}.")
        return parsed

    def fetch_ticket(self, issue_key: str) -> JiraTicket:
        """Fetch Jira ticket fields, comments, linked issues, and attachment metadata."""
        key = issue_key.strip().upper()
        path = f"/rest/api/{self.api_version}/issue/{key}"
        client = self._client()
        try:
            resp = client.get(path)
            data = self._decode_json(resp, f"Failed to fetch Jira issue {key}")
        finally:
            if self._external_client is None:
                client.close()

        fields = data.get("fields", {})
        project_key = str(fields.get("project", {}).get("key") or key.split("-")[0]).upper()
        summary = str(fields.get("summary") or "").strip()
        description = adf_to_markdown(fields.get("description")).strip()
        status = str(fields.get("status", {}).get("name") or "Unknown")
        issue_type = str(fields.get("issuetype", {}).get("name") or "Task")
        labels = [str(lb) for lb in (fields.get("labels") or [])]
        components = [str(c.get("name", "")) for c in (fields.get("components") or []) if c.get("name")]

        comments: list[JiraComment] = []
        raw_comments = fields.get("comment", {}).get("comments", [])
        for c in raw_comments:
            comments.append(
                JiraComment(
                    id=str(c.get("id", "")),
                    author=str(c.get("author", {}).get("displayName") or "unknown"),
                    body=adf_to_markdown(c.get("body")).strip(),
                    created=str(c.get("created") or ""),
                )
            )

        linked: list[JiraLinkedIssue] = []
        for link in fields.get("issuelinks") or []:
            rel_type = str(link.get("type", {}).get("name") or "relates to")
            target = link.get("inwardIssue") or link.get("outwardIssue")
            if isinstance(target, dict) and target.get("key"):
                tfields = target.get("fields", {})
                linked.append(
                    JiraLinkedIssue(
                        key=str(target["key"]),
                        summary=str(tfields.get("summary") or ""),
                        relation=rel_type,
                        status=str(tfields.get("status", {}).get("name") or ""),
                    )
                )

        attachments: list[JiraAttachment] = []
        for att in fields.get("attachment") or []:
            attachments.append(
                JiraAttachment(
                    filename=str(att.get("filename") or ""),
                    mime_type=str(att.get("mimeType") or "application/octet-stream"),
                    size_bytes=int(att.get("size") or 0),
                    content_url=str(att.get("content") or ""),
                )
            )

        browse_url = f"{self.base_url}/browse/{key}" if self.base_url else key
        return JiraTicket(
            key=key,
            project_key=project_key,
            summary=summary,
            description=description,
            status=status,
            issue_type=issue_type,
            labels=labels,
            components=components,
            comments=comments,
            linked_issues=linked,
            attachments=attachments,
            url=browse_url,
        )

    def post_comment(self, issue_key: str, markdown_body: str) -> str:
        """Post a redacted comment onto a Jira ticket and return the created comment ID."""
        key = issue_key.strip().upper()
        safe_body = self.citadel.redact_text(markdown_body)
        payload: dict[str, Any] = (
            {"body": markdown_to_adf(safe_body)}
            if self.api_version == 3
            else {"body": safe_body}
        )
        client = self._client()
        try:
            resp = client.post(f"/rest/api/{self.api_version}/issue/{key}/comment", json=payload)
            if resp.status_code >= 400:
                raise JiraError(f"Failed to post comment on {key}: HTTP {resp.status_code}")
            return str(resp.json().get("id") or "")
        finally:
            if self._external_client is None:
                client.close()

    def transition_issue(self, issue_key: str, target_status_name: str) -> bool:
        """Transition a Jira ticket to target_status_name if an eligible transition exists."""
        key = issue_key.strip().upper()
        client = self._client()
        try:
            resp = client.get(f"/rest/api/{self.api_version}/issue/{key}/transitions")
            if resp.status_code >= 400:
                raise JiraError(f"Failed to list transitions for {key}: HTTP {resp.status_code}")
            transitions = resp.json().get("transitions", [])
            target_lower = target_status_name.strip().lower()
            matched_id: str | None = None
            for tr in transitions:
                tr_name = str(tr.get("name") or "").lower()
                to_name = str(tr.get("to", {}).get("name") or "").lower()
                if target_lower in {tr_name, to_name}:
                    matched_id = str(tr.get("id"))
                    break
            if not matched_id:
                return False

            post_resp = client.post(
                f"/rest/api/{self.api_version}/issue/{key}/transitions",
                json={"transition": {"id": matched_id}},
            )
            if post_resp.status_code >= 400:
                raise JiraError(
                    f"Failed to transition {key} to '{target_status_name}': HTTP {post_resp.status_code}"
                )
            return True
        finally:
            if self._external_client is None:
                client.close()
