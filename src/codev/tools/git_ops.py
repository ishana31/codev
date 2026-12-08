"""Citadel-guarded Git workspace operations: idempotent branches, diffs, commits, and safe push."""

from __future__ import annotations

import subprocess
from pathlib import Path, PurePosixPath

from codev.security.citadel import Citadel, GuardrailViolationError


class GitOperationError(RuntimeError):
    """Raised when a local or remote git operation fails."""


class GitWorkspace:
    """Manages local git branches, diffs, Conventional Commits, and safe remote pushes."""

    def __init__(
        self,
        repo_root: Path,
        citadel: Citadel | None = None,
        artifacts_dir: str = ".codev",
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.citadel = citadel or Citadel()
        self.artifacts_prefix = PurePosixPath(artifacts_dir.replace("\\", "/")).parts[0]

    def _git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            ["git", *args],
            cwd=self.repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if check and proc.returncode != 0:
            raise GitOperationError(
                f"git {' '.join(args)} failed (exit {proc.returncode}): {(proc.stderr or proc.stdout).strip()}"
            )
        return proc

    def is_git_repo(self) -> bool:
        return (self.repo_root / ".git").exists()

    def current_branch(self) -> str:
        res = self._git("rev-parse", "--abbrev-ref", "HEAD")
        return res.stdout.strip()

    def has_remote(self, remote: str = "origin") -> bool:
        res = self._git("remote", check=False)
        return remote in {r.strip() for r in res.stdout.splitlines() if r.strip()}

    def checkout_or_create_branch(self, branch_name: str, base_branch: str = "main") -> str:
        """Idempotently switch to existing feature branch or create it from current/base ref."""
        self.citadel.validate_branch(branch_name)
        existing = self._git("branch", "--list", branch_name, check=False).stdout.strip()
        if existing:
            self._git("checkout", branch_name)
            return branch_name

        # Check if base_branch exists locally; otherwise branch from HEAD
        base_exists = (
            self._git("rev-parse", "--verify", base_branch, check=False).returncode == 0
        )
        if base_exists:
            self._git("checkout", "-b", branch_name, base_branch)
        else:
            self._git("checkout", "-b", branch_name)
        return branch_name

    def changed_files_and_diff(self) -> tuple[list[str], str]:
        """Return modified/untracked non-artifact files and full unified diff against HEAD."""
        status_out = self._git(
            "-c",
            "core.fileMode=false",
            "status",
            "--porcelain",
            "-uall",
            check=False,
        ).stdout
        changed: list[str] = []
        untracked: list[str] = []

        for raw_line in status_out.splitlines():
            if len(raw_line) < 4:
                continue
            xy = raw_line[:2]
            rel = raw_line[3:].strip().strip('"')
            if " -> " in rel:
                rel = rel.split(" -> ", 1)[1].strip()
            norm = PurePosixPath(rel.replace("\\", "/")).as_posix()
            if norm.startswith(f"{self.artifacts_prefix}/") or norm == self.artifacts_prefix:
                continue
            changed.append(norm)
            if xy == "??":
                untracked.append(norm)

        tracked_diff = self._git(
            "-c",
            "core.fileMode=false",
            "diff",
            "HEAD",
            "--",
            ".",
            f":(exclude){self.artifacts_prefix}",
            check=False,
        ).stdout
        extra_diffs: list[str] = []
        for ufile in untracked:
            abs_u = self.repo_root / ufile
            if abs_u.is_file():
                lines = abs_u.read_text(encoding="utf-8", errors="replace").splitlines()
                header = f"--- /dev/null\n+++ b/{ufile}\n@@ -0,0 +1,{len(lines)} @@\n"
                body = "\n".join(f"+{ln}" for ln in lines) + ("\n" if lines else "")
                extra_diffs.append(header + body)

        full_diff = "\n".join(part for part in [tracked_diff.rstrip(), *extra_diffs] if part)
        if full_diff and not full_diff.endswith("\n"):
            full_diff += "\n"
        return sorted(dict.fromkeys(changed)), full_diff

    def commit_changes(
        self,
        *,
        ticket_key: str,
        summary: str,
        commit_type: str = "feat",
    ) -> str:
        """Stage non-artifact changes, scan staged diff for secrets, and create a Conventional Commit."""
        branch = self.current_branch()
        self.citadel.validate_branch(branch)

        changed_files, _ = self.changed_files_and_diff()
        if not changed_files:
            return self._git("rev-parse", "HEAD").stdout.strip()

        for f in changed_files:
            allowed, reason = self.citadel.is_path_allowed(f)
            if not allowed:
                raise GuardrailViolationError(reason or f"Refusing to stage disallowed file: {f}")
            self._git("add", "--", f)

        staged_diff = self._git("diff", "--cached").stdout
        secrets = self.citadel.scan_secrets(staged_diff, only_added_diff_lines=True)
        if secrets:
            self._git("reset", "HEAD", check=False)
            raise GuardrailViolationError(
                f"Blocked commit due to secret detected in staged diff ({secrets[0].rule} at line {secrets[0].line_number})."
            )

        clean_summary = summary.strip().splitlines()[0][:72].rstrip(".")
        msg = f"{commit_type}({ticket_key.upper()}): {clean_summary}"
        self._git("commit", "-m", msg)
        return self._git("rev-parse", "HEAD").stdout.strip()

    def push_branch(self, branch_name: str, remote: str = "origin") -> None:
        """Safely push a non-protected branch without --force."""
        self.citadel.validate_branch(branch_name, allow_force_push=False)
        self._git("push", "-u", remote, branch_name)
