"""Sandboxed shell command runner with Citadel safety blocks, secret redaction, and Caveman sieve."""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from codev.observability import RunLedger
from codev.security.citadel import Citadel, GuardrailViolationError
from codev.tools.caveman import SieveResult, sieve_command_output

FORBIDDEN_COMMAND_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("git_force_push", re.compile(r"\bgit\s+push\b.*(?:\s--force\b|\s-f\b|\s--force-with-lease\b)")),
    ("gh_pr_merge", re.compile(r"\bgh\s+pr\s+merge\b")),
    ("git_push_protected", re.compile(r"\bgit\s+push\s+\S+\s+(?:HEAD:)?(?:main|master|production)\b")),
    ("destructive_rm_root", re.compile(r"\brm\s+-rf\s+/(?:\s|$)")),
]


@dataclass(slots=True)
class ShellExecutionResult:
    command: str
    exit_code: int
    sieved_output: str
    raw_chars: int
    compressed_chars: int
    duration_ms: int


class SafeShellRunner:
    """Executes workspace commands safely with output compression and secret scrubbing."""

    def __init__(
        self,
        repo_root: Path,
        citadel: Citadel | None = None,
        ledger: RunLedger | None = None,
        default_timeout_seconds: int = 180,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.citadel = citadel or Citadel()
        self.ledger = ledger or RunLedger()
        self.default_timeout_seconds = default_timeout_seconds

    def validate_command(self, command: str) -> None:
        for rule_name, pat in FORBIDDEN_COMMAND_PATTERNS:
            if pat.search(command):
                raise GuardrailViolationError(
                    f"Command blocked by Citadel shell guardrail ({rule_name}): {command}"
                )

    def run(
        self,
        command: str,
        *,
        timeout_seconds: int | None = None,
        max_output_chars: int = 8_000,
    ) -> ShellExecutionResult:
        self.ledger.check_budget()
        self.validate_command(command)
        timeout = timeout_seconds or self.default_timeout_seconds
        t0 = time.monotonic()

        try:
            proc = subprocess.run(
                command,
                cwd=self.repo_root,
                shell=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
            exit_code = proc.returncode
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            exit_code = 124
            stdout = (exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
            stderr = f"Command timed out after {timeout}s."

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        sieve: SieveResult = sieve_command_output(
            command,
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            max_chars=max_output_chars,
        )
        redacted_output = self.citadel.redact_text(sieve.output)

        self.ledger.record_command(
            command=self.citadel.redact_text(command),
            exit_code=exit_code,
            duration_ms=elapsed_ms,
            raw_chars=sieve.raw_chars,
            compressed_chars=len(redacted_output),
        )
        return ShellExecutionResult(
            command=command,
            exit_code=exit_code,
            sieved_output=redacted_output,
            raw_chars=sieve.raw_chars,
            compressed_chars=len(redacted_output),
            duration_ms=elapsed_ms,
        )
