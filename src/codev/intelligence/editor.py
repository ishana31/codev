"""SafeEditor: Surgical search-replace and file creation with Citadel + Tree-sitter syntax guard."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from codev.intelligence.parsers import check_syntax
from codev.security.citadel import Citadel, GuardrailViolationError


class EditOperationError(RuntimeError):
    """Raised when an edit violates path rules, target uniqueness, or AST syntax validity."""


@dataclass(slots=True)
class EditResult:
    file: str
    diff: str
    lines_changed: int


class SafeEditor:
    """Applies surgical file edits validated by Citadel path guardrails and Tree-sitter syntax checks."""

    def __init__(self, repo_root: Path, citadel: Citadel | None = None) -> None:
        self.repo_root = repo_root.resolve()
        self.citadel = citadel or Citadel()

    def _resolve_safe_path(self, rel_path: str) -> tuple[str, Path]:
        norm = PurePosixPath(rel_path.replace("\\", "/").removeprefix("./").lstrip("/")).as_posix()
        allowed, reason = self.citadel.is_path_allowed(norm)
        if not allowed:
            raise GuardrailViolationError(reason or f"Disallowed path: {norm}")
        abs_path = (self.repo_root / norm).resolve()
        if not abs_path.is_relative_to(self.repo_root):
            raise GuardrailViolationError(f"Path escapes repository root: {rel_path}")
        return norm, abs_path

    def read_span(self, rel_path: str, start_line: int = 1, end_line: int = 200) -> str:
        """Read bounded 1-based inclusive line range with line numbers."""
        norm, abs_path = self._resolve_safe_path(rel_path)
        if not abs_path.is_file():
            raise EditOperationError(f"File does not exist: {norm}")
        lines = abs_path.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, start_line)
        e = min(len(lines), max(s, end_line))
        numbered = [f"{ln}: {lines[ln - 1]}" for ln in range(s, e + 1)]
        return f"# {norm} (L{s}-L{e} of {len(lines)})\n" + "\n".join(numbered)

    def search_replace(
        self,
        rel_path: str,
        search_block: str,
        replace_block: str,
        *,
        validate_syntax: bool = True,
    ) -> EditResult:
        """Replace an exact unique block in rel_path and verify syntax via Tree-sitter."""
        norm, abs_path = self._resolve_safe_path(rel_path)
        if not abs_path.is_file():
            raise EditOperationError(f"Cannot edit missing file: {norm}")
        if not search_block:
            raise EditOperationError("search_block must not be empty.")

        original = abs_path.read_text(encoding="utf-8")
        # Normalize CRLF comparisons gracefully while preserving file newline style
        newline = "\r\n" if "\r\n" in original else "\n"
        orig_lf = original.replace("\r\n", "\n")
        search_lf = search_block.replace("\r\n", "\n")
        replace_lf = replace_block.replace("\r\n", "\n")

        occurrences = orig_lf.count(search_lf)
        if occurrences == 0:
            raise EditOperationError(
                f"search_block not found in '{norm}'. Read exact lines before retrying."
            )
        if occurrences > 1:
            raise EditOperationError(
                f"search_block matched {occurrences} locations in '{norm}'; include more surrounding context."
            )

        updated_lf = orig_lf.replace(search_lf, replace_lf, 1)
        if validate_syntax:
            ok, syntax_errors = check_syntax(norm, updated_lf)
            if not ok:
                raise EditOperationError(
                    f"Rejected edit to '{norm}' due to Tree-sitter syntax errors: {'; '.join(syntax_errors)}"
                )

        diff_lines = list(
            difflib.unified_diff(
                orig_lf.splitlines(keepends=True),
                updated_lf.splitlines(keepends=True),
                fromfile=f"a/{norm}",
                tofile=f"b/{norm}",
            )
        )
        diff_str = "".join(diff_lines)
        changed_count = sum(
            1
            for ln in diff_lines
            if (ln.startswith("+") and not ln.startswith("+++"))
            or (ln.startswith("-") and not ln.startswith("---"))
        )

        final_content = updated_lf.replace("\n", newline) if newline == "\r\n" else updated_lf
        abs_path.write_text(final_content, encoding="utf-8")
        return EditResult(file=norm, diff=diff_str, lines_changed=changed_count)

    def write_file(
        self,
        rel_path: str,
        content: str,
        *,
        overwrite: bool = False,
        validate_syntax: bool = True,
    ) -> EditResult:
        """Create or overwrite a file within allowed paths after Tree-sitter syntax validation."""
        norm, abs_path = self._resolve_safe_path(rel_path)
        if abs_path.exists() and not overwrite:
            raise EditOperationError(
                f"File '{norm}' already exists; prefer search_replace or pass overwrite=True."
            )

        content_lf = content.replace("\r\n", "\n")
        if validate_syntax:
            ok, syntax_errors = check_syntax(norm, content_lf)
            if not ok:
                raise EditOperationError(
                    f"Rejected write to '{norm}' due to Tree-sitter syntax errors: {'; '.join(syntax_errors)}"
                )

        prior_lf = (
            abs_path.read_text(encoding="utf-8").replace("\r\n", "\n") if abs_path.is_file() else ""
        )
        diff_lines = list(
            difflib.unified_diff(
                prior_lf.splitlines(keepends=True),
                content_lf.splitlines(keepends=True),
                fromfile=f"a/{norm}" if prior_lf else "/dev/null",
                tofile=f"b/{norm}",
            )
        )
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_text(content_lf, encoding="utf-8")
        changed_count = sum(
            1
            for ln in diff_lines
            if (ln.startswith("+") and not ln.startswith("+++"))
            or (ln.startswith("-") and not ln.startswith("---"))
        )
        return EditResult(file=norm, diff="".join(diff_lines), lines_changed=changed_count)
