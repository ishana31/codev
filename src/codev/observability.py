"""Structured telemetry, audit trail, and token/cost/wall-clock budget ledger."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from codev.config.schema import BudgetsConfig


class BudgetExceededError(RuntimeError):
    """Raised when a run exceeds configured token, cost, or wall-time budgets."""


# Approximate conservative USD per 1M tokens when provider does not report exact cost
DEFAULT_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3.8-flash": (0.20, 0.80),
    "gemini-4-hydrogen": (0.25, 1.00),
    "gemini-4-neon": (1.00, 5.00),
    "gemini-4-carbon": (2.00, 10.00),
    "default": (1.50, 6.00),
}


@dataclass(slots=True)
class ModelCallRecord:
    timestamp: str
    role: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    duration_ms: int


@dataclass(slots=True)
class CommandRecord:
    timestamp: str
    command: str
    exit_code: int
    duration_ms: int
    raw_chars: int
    compressed_chars: int


@dataclass(slots=True)
class DecisionRecord:
    timestamp: str
    stage: str
    summary: str
    metadata: dict[str, Any] = field(default_factory=dict)


class RunLedger:
    """Tracks token usage, cost, wall-clock time, commands, and agent decisions for a run."""

    def __init__(self, budgets: BudgetsConfig | None = None, started_at: float | None = None) -> None:
        self.budgets = budgets or BudgetsConfig()
        self.started_monotonic = started_at if started_at is not None else time.monotonic()
        self.started_iso = datetime.now(UTC).isoformat()
        self.model_calls: list[ModelCallRecord] = []
        self.commands: list[CommandRecord] = []
        self.decisions: list[DecisionRecord] = []

    @property
    def total_input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.model_calls)

    @property
    def total_output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.model_calls)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def total_cost_usd(self) -> float:
        return round(sum(c.cost_usd for c in self.model_calls), 6)

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.started_monotonic)

    def check_budget(self) -> None:
        """Raise BudgetExceededError if any configured limit has been exceeded."""
        max_seconds = self.budgets.max_wall_time_minutes * 60.0
        if self.elapsed_seconds > max_seconds:
            raise BudgetExceededError(
                f"Wall-time budget exceeded: {self.elapsed_seconds:.1f}s > {max_seconds:.1f}s"
            )
        if self.total_tokens > self.budgets.max_tokens_per_run:
            raise BudgetExceededError(
                f"Token budget exceeded: {self.total_tokens} > {self.budgets.max_tokens_per_run}"
            )
        if self.total_cost_usd > self.budgets.max_cost_usd:
            raise BudgetExceededError(
                f"Cost budget exceeded: ${self.total_cost_usd:.4f} > ${self.budgets.max_cost_usd:.2f}"
            )

    def estimate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        rates = DEFAULT_MODEL_PRICING_PER_1M.get(model)
        if rates is None:
            for prefix, candidate_rates in DEFAULT_MODEL_PRICING_PER_1M.items():
                if prefix != "default" and prefix in model:
                    rates = candidate_rates
                    break
        in_rate, out_rate = rates or DEFAULT_MODEL_PRICING_PER_1M["default"]
        return (input_tokens / 1_000_000.0) * in_rate + (output_tokens / 1_000_000.0) * out_rate

    def record_model_call(
        self,
        *,
        role: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        duration_ms: int,
        explicit_cost_usd: float | None = None,
    ) -> None:
        cost = (
            explicit_cost_usd
            if explicit_cost_usd is not None
            else self.estimate_cost(model, input_tokens, output_tokens)
        )
        self.model_calls.append(
            ModelCallRecord(
                timestamp=datetime.now(UTC).isoformat(),
                role=role,
                model=model,
                input_tokens=max(0, input_tokens),
                output_tokens=max(0, output_tokens),
                cost_usd=round(cost, 6),
                duration_ms=max(0, duration_ms),
            )
        )
        self.check_budget()

    def record_command(
        self,
        *,
        command: str,
        exit_code: int,
        duration_ms: int,
        raw_chars: int,
        compressed_chars: int,
    ) -> None:
        self.commands.append(
            CommandRecord(
                timestamp=datetime.now(UTC).isoformat(),
                command=command,
                exit_code=exit_code,
                duration_ms=max(0, duration_ms),
                raw_chars=raw_chars,
                compressed_chars=compressed_chars,
            )
        )
        self.check_budget()

    def record_decision(self, stage: str, summary: str, **metadata: Any) -> None:
        self.decisions.append(
            DecisionRecord(
                timestamp=datetime.now(UTC).isoformat(),
                stage=stage,
                summary=summary,
                metadata=metadata,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_iso,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "totals": {
                "input_tokens": self.total_input_tokens,
                "output_tokens": self.total_output_tokens,
                "total_tokens": self.total_tokens,
                "cost_usd": self.total_cost_usd,
                "model_calls": len(self.model_calls),
                "commands_run": len(self.commands),
            },
            "budgets": self.budgets.model_dump(),
            "model_calls": [asdict(c) for c in self.model_calls],
            "commands": [asdict(c) for c in self.commands],
            "decisions": [asdict(d) for d in self.decisions],
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def restore_from_dict(self, data: dict[str, Any]) -> None:
        """Restore prior model calls, commands, and decisions when resuming a checkpoint."""
        for mc in data.get("model_calls", []):
            self.model_calls.append(ModelCallRecord(**mc))
        for cmd in data.get("commands", []):
            self.commands.append(CommandRecord(**cmd))
        for dec in data.get("decisions", []):
            self.decisions.append(DecisionRecord(**dec))
