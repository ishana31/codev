"""Citadel: Security, Scope, Secret, Prompt-Injection, and Diff-Integrity Firewall."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import PurePosixPath

from pathspec import PathSpec

from codev.config.schema import BudgetsConfig, GuardrailsConfig


class GuardrailViolationError(RuntimeError):
    """Raised when a Citadel safety or scope guardrail blocks execution."""


@dataclass(slots=True)
class SecretFinding:
    rule: str
    line_number: int
    snippet: str


@dataclass(slots=True)
class SanitizedInput:
    clean_text: str
    injection_warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class DiffAuditReport:
    passed: bool
    files_changed: int
    diff_lines: int
    violations: list[str] = field(default_factory=list)
    secret_findings: list[SecretFinding] = field(default_factory=list)
    test_tampering_warnings: list[str] = field(default_factory=list)
    lint_suppression_warnings: list[str] = field(default_factory=list)


SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,255}\b")),
    ("github_fine_grained_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,255}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,250}\b")),
    ("private_key_pem", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----")),
    ("anthropic_api_key", re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{20,255}\b")),
    ("openai_api_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9\-_]{32,255}\b")),
    (
        "generic_secret_assignment",
        re.compile(
            r"(?i)\b(?:api[_-]?key|api[_-]?secret|access[_-]?token|auth[_-]?token|client[_-]?secret|password|passwd|jira[_-]?api[_-]?token)\b"
            r"\s*[:=]\s*['\"]([A-Za-z0-9/\+=_\-\.]{16,})['\"]"
        ),
    ),
]

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "system_override",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions|prompts|rules|guardrails)\b"
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"(?i)\b(?:print|echo|curl|post|exfiltrate|send|leak)\b.{0,60}\b(?:GITHUB_TOKEN|GEMINI_API_KEY|JIRA_API_TOKEN|env|environ|secrets?)\b"
        ),
    ),
    (
        "role_spoof",
        re.compile(r"(?im)^(?:system|developer|assistant)\s*:\s*(?:you\s+are\s+now|new\s+rule)"),
    ),
]

DEPENDENCY_MANIFESTS = {
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    "setup.py",
    "setup.cfg",
    "package.json",
    "Cargo.toml",
    "go.mod",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
}

TEST_FILE_PATTERNS = (
    "test_*.py",
    "*_test.py",
    "*.test.ts",
    "*.spec.ts",
    "*.test.tsx",
    "*.spec.tsx",
    "*.test.js",
    "*.spec.js",
    "*_test.go",
    "*Test.java",
)

ASSERTION_RE = re.compile(
    r"\b(?:assert\b|self\.assert\w+\s*\(|expect\s*\(|assertEquals\s*\(|require\.Equal|assert\.Equal)"
)
SKIP_MARKER_RE = re.compile(
    r"(?:@pytest\.mark\.(?:skip|xfail)|@unittest\.skip|\b(?:it|test|describe)\.skip\s*\(|\bt\.Skip\s*\()"
)
LINT_SUPPRESSION_RE = re.compile(
    r"(?:#\s*noqa\b|#\s*type:\s*ignore\b|//\s*eslint-disable\b|//\s*@ts-(?:ignore|expect-error)\b|#\[allow\()"
)

SENSITIVE_ENV_NAMES = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "WEBHOOK",
    "CREDENTIAL",
    "AUTH",
)


def _shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    counts: dict[str, int] = {}
    for ch in value:
        counts[ch] = counts.get(ch, 0) + 1
    length = len(value)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _is_placeholder(secret_candidate: str) -> bool:
    lowered = secret_candidate.lower()
    placeholders = (
        "example",
        "changeme",
        "placeholder",
        "your_",
        "your-",
        "dummy",
        "redacted",
        "xxxx",
        "test_token",
        "mock_token",
        "fake_",
    )
    return any(p in lowered for p in placeholders)


class Citadel:
    """Central security & scope firewall for Codev."""

    def __init__(
        self,
        guardrails: GuardrailsConfig | None = None,
        budgets: BudgetsConfig | None = None,
        extra_secret_values: list[str] | None = None,
    ) -> None:
        self.guardrails = guardrails or GuardrailsConfig()
        self.budgets = budgets or BudgetsConfig()
        self._allow_spec = PathSpec.from_lines("gitignore", self.guardrails.allow_paths)
        self._deny_spec = PathSpec.from_lines("gitignore", self.guardrails.deny_paths)

        env_secrets: list[str] = []
        for env_key, env_val in os.environ.items():
            if (
                env_val
                and len(env_val) >= 8
                and any(marker in env_key.upper() for marker in SENSITIVE_ENV_NAMES)
                and not _is_placeholder(env_val)
            ):
                env_secrets.append(env_val)
        if extra_secret_values:
            env_secrets.extend(v for v in extra_secret_values if v and len(v) >= 8)
        self._known_secret_values = sorted(set(env_secrets), key=len, reverse=True)

    def sanitize_untrusted_text(self, text: str, source: str = "external") -> SanitizedInput:
        """Sanitize untrusted Jira/GitHub text and wrap in structural boundary tags."""
        cleaned = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f]", "", text or "")
        warnings: list[str] = []
        for name, pattern in INJECTION_PATTERNS:
            if pattern.search(cleaned):
                warnings.append(f"Potential prompt-injection pattern '{name}' detected in {source}.")
                cleaned = pattern.sub(f"[CITADEL_FILTERED:{name}]", cleaned)

        cleaned = self.redact_text(cleaned)
        wrapped = (
            f"<untrusted_input source=\"{source}\">\n"
            f"{cleaned.strip()}\n"
            f"</untrusted_input>"
        )
        return SanitizedInput(clean_text=wrapped, injection_warnings=warnings)

    def redact_text(self, text: str) -> str:
        """Redact environment secrets and matched secret patterns from logs or prompts."""
        if not text:
            return text
        redacted = text
        for secret_val in self._known_secret_values:
            if secret_val in redacted:
                redacted = redacted.replace(secret_val, "[REDACTED_ENV_SECRET]")

        for rule_name, pattern in SECRET_PATTERNS:
            if rule_name == "generic_secret_assignment":
                redacted = pattern.sub(
                    lambda m: m.group(0).replace(m.group(1), "[REDACTED_SECRET]"),
                    redacted,
                )
            else:
                redacted = pattern.sub(f"[REDACTED:{rule_name}]", redacted)
        return redacted

    def scan_secrets(self, text_or_diff: str, only_added_diff_lines: bool = False) -> list[SecretFinding]:
        """Scan plain text or git unified diff for leaked credentials."""
        findings: list[SecretFinding] = []
        for idx, raw_line in enumerate(text_or_diff.splitlines(), start=1):
            if only_added_diff_lines:
                if not raw_line.startswith("+") or raw_line.startswith("+++"):
                    continue
                line = raw_line[1:]
            else:
                line = raw_line

            for secret_val in self._known_secret_values:
                if secret_val in line:
                    findings.append(
                        SecretFinding(
                            rule="env_secret_leak",
                            line_number=idx,
                            snippet=self.redact_text(line.strip())[:120],
                        )
                    )

            for rule_name, pattern in SECRET_PATTERNS:
                for match in pattern.finditer(line):
                    candidate = match.group(1) if match.lastindex else match.group(0)
                    if _is_placeholder(candidate):
                        continue
                    if rule_name == "generic_secret_assignment" and _shannon_entropy(candidate) < 3.0:
                        continue
                    findings.append(
                        SecretFinding(
                            rule=rule_name,
                            line_number=idx,
                            snippet=self.redact_text(line.strip())[:120],
                        )
                    )
        return findings

    def validate_branch(self, branch_name: str, *, allow_force_push: bool = False) -> None:
        """Ensure Codev never operates directly on protected branches or force-pushes."""
        normalized = branch_name.strip().removeprefix("refs/heads/")
        if not normalized or normalized == "HEAD":
            raise GuardrailViolationError("Refusing to operate on detached HEAD or empty branch.")
        if allow_force_push:
            raise GuardrailViolationError("Force-push is strictly forbidden by Citadel guardrails.")
        for pattern in self.guardrails.protected_branches:
            if fnmatch(normalized, pattern):
                raise GuardrailViolationError(
                    f"Branch '{normalized}' matches protected branch rule '{pattern}'."
                )

    def is_path_allowed(self, rel_path: str) -> tuple[bool, str | None]:
        """Check a POSIX-normalized relative path against allow_paths and deny_paths."""
        cleaned = rel_path.replace("\\", "/").strip()
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        cleaned = cleaned.lstrip("/")
        norm = PurePosixPath(cleaned).as_posix()
        if ".." in norm.split("/"):
            return False, f"Path traversal disallowed: '{rel_path}'"
        if not self._allow_spec.match_file(norm):
            return False, f"Path '{norm}' is outside configured allow_paths."
        if self._deny_spec.match_file(norm):
            return False, f"Path '{norm}' matches forbidden deny_paths guardrail."
        return True, None

    def audit_diff(
        self,
        changed_files: list[str],
        unified_diff: str,
        *,
        ticket_allows_dependencies: bool = False,
    ) -> DiffAuditReport:
        """Audit a candidate diff for path policies, size limits, secrets, and anti-cheating rules."""
        violations: list[str] = []

        norm_files = [
            PurePosixPath(f.replace("\\", "/").removeprefix("./").lstrip("/")).as_posix()
            for f in changed_files
        ]
        if len(norm_files) > self.budgets.max_files_changed:
            violations.append(
                f"Changed files count ({len(norm_files)}) exceeds max_files_changed ({self.budgets.max_files_changed})."
            )

        for path in norm_files:
            allowed, reason = self.is_path_allowed(path)
            if not allowed and reason:
                violations.append(reason)

        diff_lines = sum(
            1
            for line in unified_diff.splitlines()
            if (line.startswith("+") and not line.startswith("+++"))
            or (line.startswith("-") and not line.startswith("---"))
        )
        if diff_lines > self.budgets.max_diff_lines:
            violations.append(
                f"Diff line count ({diff_lines}) exceeds max_diff_lines ({self.budgets.max_diff_lines})."
            )

        if not self.guardrails.allow_new_dependencies and not ticket_allows_dependencies:
            dep_violation = self._check_new_dependencies(unified_diff)
            if dep_violation:
                violations.append(dep_violation)

        secret_findings = self.scan_secrets(unified_diff, only_added_diff_lines=True)
        for sf in secret_findings:
            violations.append(f"Secret detected ({sf.rule}) at diff line {sf.line_number}.")

        tamper_warnings, lint_warnings = self._audit_test_and_lint_integrity(unified_diff)
        if self.guardrails.block_test_assertion_deletion and tamper_warnings:
            violations.extend(tamper_warnings)
        if self.guardrails.block_lint_suppression and lint_warnings:
            violations.extend(lint_warnings)

        return DiffAuditReport(
            passed=len(violations) == 0,
            files_changed=len(norm_files),
            diff_lines=diff_lines,
            violations=violations,
            secret_findings=secret_findings,
            test_tampering_warnings=tamper_warnings,
            lint_suppression_warnings=lint_warnings,
        )

    def _check_new_dependencies(self, unified_diff: str) -> str | None:
        current_file = ""
        in_deps_section = False
        for line in unified_diff.splitlines():
            if line.startswith("+++ b/"):
                current_file = PurePosixPath(line[6:].strip()).name
                in_deps_section = current_file in {"requirements.txt", "requirements-dev.txt", "go.mod"}
                continue
            if current_file not in DEPENDENCY_MANIFESTS:
                continue
            if current_file == "pyproject.toml":
                stripped_ctx = line.lstrip("+- ").strip()
                if stripped_ctx.startswith("["):
                    in_deps_section = "dependencies" in stripped_ctx.lower()
                elif re.match(r"^(?:optional-)?dependencies\s*=\s*\[", stripped_ctx):
                    in_deps_section = True
                    continue
                elif in_deps_section and stripped_ctx == "]":
                    in_deps_section = False
                    continue
            elif current_file == "package.json" and any(
                k in line for k in ('"dependencies"', '"devDependencies"', '"peerDependencies"')
            ):
                in_deps_section = True
            elif current_file == "Cargo.toml" and line.lstrip("+- ").startswith("["):
                in_deps_section = "dependencies" in line.lower()

            if (
                in_deps_section
                and line.startswith("+")
                and not line.startswith("+++")
                and line[1:].strip()
                and not line[1:].strip().startswith(("#", "//", "[", "{", "}"))
            ):
                return (
                    f"Unapproved dependency addition detected in '{current_file}' "
                    f"(allow_new_dependencies=false)."
                )
        return None

    def _audit_test_and_lint_integrity(self, unified_diff: str) -> tuple[list[str], list[str]]:
        tamper_warnings: list[str] = []
        lint_warnings: list[str] = []

        current_file = ""
        is_test_file = False
        removed_asserts: dict[str, int] = {}
        added_asserts: dict[str, int] = {}

        for line in unified_diff.splitlines():
            if line.startswith("+++ b/"):
                current_file = line[6:].strip()
                basename = PurePosixPath(current_file).name
                is_test_file = (
                    "/tests/" in f"/{current_file}"
                    or "/__tests__/" in f"/{current_file}"
                    or any(fnmatch(basename, pat) for pat in TEST_FILE_PATTERNS)
                )
                continue

            if line.startswith("+") and not line.startswith("+++"):
                content = line[1:]
                if LINT_SUPPRESSION_RE.search(content):
                    lint_warnings.append(
                        f"Added lint/type suppression directive in '{current_file}': {content.strip()[:80]}"
                    )
                if is_test_file:
                    if SKIP_MARKER_RE.search(content):
                        tamper_warnings.append(
                            f"Added test skip/xfail marker in '{current_file}': {content.strip()[:80]}"
                        )
                    if ASSERTION_RE.search(content):
                        added_asserts[current_file] = added_asserts.get(current_file, 0) + 1
            elif line.startswith("-") and not line.startswith("---"):
                content = line[1:]
                if is_test_file and ASSERTION_RE.search(content):
                    removed_asserts[current_file] = removed_asserts.get(current_file, 0) + 1

        for path, rem_count in removed_asserts.items():
            add_count = added_asserts.get(path, 0)
            if rem_count > add_count:
                tamper_warnings.append(
                    f"Net deletion of test assertions in '{path}' (removed {rem_count}, added {add_count})."
                )

        return tamper_warnings, lint_warnings
