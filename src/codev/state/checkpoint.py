"""Portable JSON checkpoint store for resumable stateless GitHub Actions and local CLI runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class RunCheckpointStore:
    """Persists and restores LangGraph workflow state dictionaries per ticket."""

    def __init__(self, repo_root: Path, artifacts_dir: str = ".codev/runs") -> None:
        self.base_dir = repo_root.resolve() / artifacts_dir

    def checkpoint_path(self, ticket_key: str) -> Path:
        return self.base_dir / ticket_key.strip().upper() / "checkpoint.json"

    def save(self, ticket_key: str, state: dict[str, Any]) -> Path:
        path = self.checkpoint_path(ticket_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {k: v for k, v in state.items() if not k.startswith("_")}
        path.write_text(json.dumps(serializable, indent=2, default=str), encoding="utf-8")
        return path

    def load(self, ticket_key: str) -> dict[str, Any] | None:
        path = self.checkpoint_path(ticket_key)
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        return data
