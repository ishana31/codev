"""Git temporal co-change analyzer to surface coupled specs, docs, configs, and tests."""

from __future__ import annotations

import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(slots=True)
class CoChangeEdge:
    file_a: str
    file_b: str
    shared_commits: int
    confidence: float  # P(file_b changes | file_a changes)


def mine_git_cochanges(
    repo_root: Path,
    *,
    max_commits: int = 120,
    max_files_per_commit: int = 25,
    min_shared_commits: int = 1,
) -> list[CoChangeEdge]:
    """Mine recent git history to identify files (especially .md specs/docs) that co-evolve."""
    if not (repo_root / ".git").exists():
        return []

    try:
        proc = subprocess.run(
            ["git", "log", f"-n{max_commits}", "--name-only", "--pretty=format:__COMMIT__"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    if proc.returncode != 0 or not proc.stdout:
        return []

    commits: list[list[str]] = []
    current: list[str] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "__COMMIT__":
            if current:
                commits.append(list(dict.fromkeys(current)))
                current = []
        else:
            norm = PurePosixPath(line.replace("\\", "/")).as_posix()
            current.append(norm)
    if current:
        commits.append(list(dict.fromkeys(current)))

    file_freq: dict[str, int] = defaultdict(int)
    pair_freq: dict[tuple[str, str], int] = defaultdict(int)

    for files in commits:
        if len(files) < 2 or len(files) > max_files_per_commit:
            continue
        for f in files:
            file_freq[f] += 1
        sorted_files = sorted(files)
        for i in range(len(sorted_files)):
            for j in range(i + 1, len(sorted_files)):
                pair_freq[(sorted_files[i], sorted_files[j])] += 1

    edges: list[CoChangeEdge] = []
    for (fa, fb), shared in pair_freq.items():
        if shared < min_shared_commits:
            continue
        conf_ab = round(shared / max(1, file_freq[fa]), 3)
        conf_ba = round(shared / max(1, file_freq[fb]), 3)
        edges.append(CoChangeEdge(file_a=fa, file_b=fb, shared_commits=shared, confidence=conf_ab))
        edges.append(CoChangeEdge(file_a=fb, file_b=fa, shared_commits=shared, confidence=conf_ba))

    return edges
