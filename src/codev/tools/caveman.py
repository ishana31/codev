"""Caveman: Unified inter-agent token compressor and rtk-style terminal output sieve."""

from __future__ import annotations

import re
from dataclasses import dataclass

ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

FILLER_PHRASES_RE = re.compile(
    r"(?im)^(?:"
    r"sure[,!.]?\s*(?:here\s+is|i\s+can\s+help[^.\n]*[.\n])?|"
    r"certainly[,!.]?\s*|"
    r"of\s+course[,!.]?\s*|"
    r"i\s+have\s+carefully\s+analyzed[^.\n]*\.\s*|"
    r"let['’]s\s+break\s+this\s+down[^:\n]*:\s*|"
    r"in\s+conclusion[,:]?\s*|"
    r"to\s+summarize[,:]?\s*|"
    r"hope\s+this\s+helps[!.]?\s*"
    r")"
)

VERBOSE_CONNECTORS = [
    (re.compile(r"\bin order to\b", re.IGNORECASE), "to"),
    (re.compile(r"\bdue to the fact that\b", re.IGNORECASE), "because"),
    (re.compile(r"\bat this point in time\b", re.IGNORECASE), "now"),
    (re.compile(r"\bit is important to note that\s+", re.IGNORECASE), ""),
    (re.compile(r"\bplease note that\s+", re.IGNORECASE), ""),
    (re.compile(r"\bas mentioned earlier[, ]*", re.IGNORECASE), ""),
]

PASSING_LINE_PATTERNS = [
    re.compile(r"^\s*(?:tests/|src/)?\S+::\S+\s+PASSED(?:\s+\[\s*\d+%\])?\s*$"),
    re.compile(r"^\s*[✓✔]\s+.+$"),
    re.compile(r"^\s*PASS\s+\S+.*$"),
    re.compile(r"^\s*ok\s+\S+\s+[\d.]+s.*$"),
    re.compile(r"^\s*test\s+\S+\s+\.\.\.\s+ok\s*$"),
    re.compile(r"^\s*(?:Downloading|Downloaded|Compiling|Installing|Fetching|Resolving)\s+\S+.*$"),
]

ERROR_ANCHOR_RE = re.compile(
    r"(?:FAIL|FAILED|ERROR|Exception|Traceback|AssertionError|SyntaxError|TypeError|ValueError|"
    r"panic:|error\[E\d+\]|\S+\.\w+:\d+:\d+:\s*(?:error|warning)|={3,}\s*FAILURES\s*={3,}|"
    r"short test summary info)"
)


@dataclass(slots=True)
class SieveResult:
    output: str
    raw_chars: int
    compressed_chars: int
    dropped_passing_lines: int
    deduplicated_lines: int

    @property
    def savings_ratio(self) -> float:
        if self.raw_chars <= 0:
            return 0.0
        return round(max(0.0, 1.0 - (self.compressed_chars / self.raw_chars)), 4)


def caveman_system_directive() -> str:
    """Return system prompt snippet enforcing high-signal telegraphic agent output."""
    return (
        "CAVEMAN PROTOCOL: Zero pleasantries, preambles, or filler prose. "
        "Communicate in dense, exact engineering fragments. "
        "NEVER abbreviate or alter file paths, symbol names, line numbers, code snippets, or error messages."
    )


def compress_agent_message(text: str, max_chars: int = 12_000) -> str:
    """Strip conversational padding fromprose while preserving fenced code blocks verbatim."""
    if not text:
        return ""

    segments = re.split(r"(```[\s\S]*?```)", text)
    compressed_parts: list[str] = []

    for idx, seg in enumerate(segments):
        if idx % 2 == 1:
            # Code block: preserve 100% verbatim
            compressed_parts.append(seg)
            continue

        cleaned = FILLER_PHRASES_RE.sub("", seg)
        for pattern, replacement in VERBOSE_CONNECTORS:
            cleaned = pattern.sub(replacement, cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        compressed_parts.append(cleaned)

    joined = "".join(compressed_parts).strip()
    if len(joined) <= max_chars:
        return joined

    head = max_chars // 2
    tail = max_chars - head - 40
    return f"{joined[:head]}\n...[CAVEMAN_TRUNCATED]...\n{joined[-tail:]}"


def strip_ansi_and_progress(raw: str) -> str:
    """Strip ANSI escape codes and carriage-return progress bar redraws."""
    no_ansi = ANSI_ESCAPE_RE.sub("", raw)
    normalized_lines: list[str] = []
    for line in no_ansi.splitlines():
        if "\r" in line:
            # Keep only final frame after carriage return (progress bar overwrite)
            line = line.rsplit("\r", 1)[-1]
        normalized_lines.append(line.rstrip())
    return "\n".join(normalized_lines)


def sieve_command_output(
    command: str,
    stdout: str,
    stderr: str = "",
    exit_code: int = 0,
    max_chars: int = 8_000,
) -> SieveResult:
    """Compress verbose build/lint/test output (rtk-style): drop passing noise, keep all failures."""
    combined_raw = stdout if not stderr else f"{stdout}\n{stderr}".strip()
    raw_chars = len(combined_raw)
    if raw_chars == 0:
        msg = f"[exit={exit_code}] (no output)"
        return SieveResult(msg, 0, len(msg), 0, 0)

    cleaned = strip_ansi_and_progress(combined_raw)
    lines = cleaned.splitlines()

    kept_lines: list[str] = []
    dropped_passing = 0
    deduped = 0
    seen_counts: dict[str, int] = {}

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if kept_lines and kept_lines[-1] != "":
                kept_lines.append("")
            continue

        if any(pat.match(line) for pat in PASSING_LINE_PATTERNS):
            dropped_passing += 1
            continue

        # Collapse pure pytest dot-progress lines like "........F.." if all dots
        if re.fullmatch(r"[\.s]+(?:\s+\[\s*\d+%\])?", stripped):
            dropped_passing += 1
            continue

        # Deduplicate repeated identical compiler/deprecation warnings after 2 occurrences
        count = seen_counts.get(stripped, 0) + 1
        seen_counts[stripped] = count
        if count > 2 and not stripped.startswith(("File ", "at ", "  File ", "E   ", ">   ")):
            deduped += 1
            if count == 3:
                kept_lines.append(f"... [repeated line suppressed: {stripped[:90]}]")
            continue

        kept_lines.append(line)

    # On green exit, keep concise tail summary
    if exit_code == 0 and len("\n".join(kept_lines)) > 1_200:
        summary_tail = [ln for ln in kept_lines if ln.strip()][-12:]
        header = f"[exit=0 | compressed {dropped_passing} passing/progress lines]"
        compact = header + "\n" + "\n".join(summary_tail)
        return SieveResult(
            output=compact[:max_chars],
            raw_chars=raw_chars,
            compressed_chars=min(len(compact), max_chars),
            dropped_passing_lines=dropped_passing,
            deduplicated_lines=deduped,
        )

    body = "\n".join(kept_lines).strip()
    meta_parts = [f"exit={exit_code}"]
    if dropped_passing:
        meta_parts.append(f"dropped_passing={dropped_passing}")
    if deduped:
        meta_parts.append(f"deduped={deduped}")
    prefix = f"[{', '.join(meta_parts)}]\n"

    full = prefix + body if body else prefix.rstrip()
    if len(full) > max_chars:
        full = _focus_on_error_windows(prefix, kept_lines, max_chars)

    return SieveResult(
        output=full,
        raw_chars=raw_chars,
        compressed_chars=len(full),
        dropped_passing_lines=dropped_passing,
        deduplicated_lines=deduped,
    )


def _focus_on_error_windows(prefix: str, lines: list[str], max_chars: int) -> str:
    """Extract error anchor windows + final summary lines so tracebacks survive truncation."""
    selected_indices: set[int] = set()
    total = len(lines)

    for i, line in enumerate(lines):
        if ERROR_ANCHOR_RE.search(line):
            for j in range(max(0, i - 3), min(total, i + 18)):
                selected_indices.add(j)

    # Always include last 20 summary lines
    for j in range(max(0, total - 20), total):
        selected_indices.add(j)

    if not selected_indices:
        budget = max_chars - len(prefix) - 40
        joined = "\n".join(lines)
        return f"{prefix}{joined[: budget // 2]}\n...[SIEVE_OMITTED]...\n{joined[-(budget // 2) :]}"

    ordered = sorted(selected_indices)
    chunks: list[str] = []
    prev = -2
    for idx in ordered:
        if prev >= 0 and idx > prev + 1:
            chunks.append("... [non-error lines omitted] ...")
        chunks.append(lines[idx])
        prev = idx

    assembled = prefix + "\n".join(chunks)
    if len(assembled) <= max_chars:
        return assembled

    budget = max_chars - len(prefix) - 35
    body = "\n".join(chunks)
    return f"{prefix}{body[: int(budget * 0.65)]}\n...[SIEVE_TRUNCATED]...\n{body[-int(budget * 0.35) :]}"
