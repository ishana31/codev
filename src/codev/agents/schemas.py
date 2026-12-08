"""Typed Pydantic schemas for Codev multi-agent contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SeedSpec(BaseModel):
    """Structured ticket specification produced by Ouroboros intake."""

    ticket_key: str
    title: str
    goal: str
    acceptance_criteria: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    non_goals: list[str] = Field(default_factory=list)
    ambiguity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    contradictions: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list)
    requires_new_dependencies: bool = False
    subtasks: list[str] = Field(default_factory=list)


class PlannedFileChange(BaseModel):
    path: str
    action: Literal["modify", "create"] = "modify"
    rationale: str
    reused_symbols: list[str] = Field(default_factory=list)


class ExecutionPlan(BaseModel):
    """Minimal implementation plan produced by Planner + Ponytail."""

    ticket_key: str
    branch_name: str
    summary: str
    files_to_change: list[PlannedFileChange] = Field(default_factory=list)
    new_symbols_proposed: list[str] = Field(default_factory=list)
    new_dependencies_proposed: list[str] = Field(default_factory=list)
    spec_files_to_update: list[str] = Field(default_factory=list)
    test_strategy: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    ponytail_notes: list[str] = Field(default_factory=list)
    subtasks: list[str] = Field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [
            f"# Codev Implementation Plan: `{self.ticket_key}`",
            "",
            f"**Target Branch:** `{self.branch_name}`",
            "",
            "## Summary",
            self.summary.strip(),
            "",
            "## Files to Change",
        ]
        if self.files_to_change:
            for fc in self.files_to_change:
                reuse = f" *(reuses: `{', '.join(fc.reused_symbols)}`)*" if fc.reused_symbols else ""
                lines.append(f"- **`{fc.path}`** ({fc.action}): {fc.rationale}{reuse}")
        else:
            lines.append("- *(none)*")

        lines.extend(["", "## Spec & Documentation Updates"])
        if self.spec_files_to_update:
            for doc in self.spec_files_to_update:
                lines.append(f"- `{doc}`")
        else:
            lines.append("- No spec/doc changes required.")

        lines.extend(["", "## Test Strategy"])
        for ts in self.test_strategy or ["Run existing and newly added unit/integration tests."]:
            lines.append(f"- {ts}")

        lines.extend(["", "## Risks & Edge Cases"])
        for r in self.risks or ["Low blast radius; covered by automated test suite."]:
            lines.append(f"- {r}")

        if self.ponytail_notes:
            lines.extend(["", "## Ponytail YAGNI & Reuse Check"])
            for note in self.ponytail_notes:
                lines.append(f"- {note}")

        if self.subtasks:
            lines.extend(["", "## Subtask Breakdown"])
            for i, st in enumerate(self.subtasks, start=1):
                lines.append(f"{i}. {st}")

        return "\n".join(lines) + "\n"


class FileEditInstruction(BaseModel):
    path: str
    operation: Literal["search_replace", "write_file"] = "search_replace"
    search_block: str = ""
    replace_block: str = ""
    full_content: str = ""
    explanation: str = ""


class CoderPatchBatch(BaseModel):
    """Structured edits emitted by Coder during initial implementation or self-repair."""

    thought_summary: str
    edits: list[FileEditInstruction] = Field(default_factory=list)
    give_up_reason: str | None = None


class DocUpdateBatch(BaseModel):
    """Documentation updates emitted by DocsSync stage."""

    updated_summary: str = ""
    edits: list[FileEditInstruction] = Field(default_factory=list)


class ReviewVerdict(BaseModel):
    """Fresh-context adversarial code review verdict."""

    approved: bool
    confidence_score: int = Field(ge=0, le=100)
    summary: str
    blocking_issues: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
