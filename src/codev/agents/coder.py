"""CoderAgent: Implements plans, repairs failing builds/tests, and addresses review feedback."""

from __future__ import annotations

from pathlib import Path

from codev.agents.schemas import (
    CoderPatchBatch,
    ExecutionPlan,
    FileEditInstruction,
    SeedSpec,
)
from codev.intelligence.codegraph import CodeGraph
from codev.intelligence.editor import EditOperationError, SafeEditor
from codev.models.router import ModelRouter
from codev.tools.ponytail import ponytail_system_directive

CODER_SYSTEM_PROMPT = """You are the Staff Software Engineer (Coder) of Codev.
Implement the approved ExecutionPlan cleanly, minimally, and accurately.
Rules:
- For existing files, use operation='search_replace' and copy search_block VERBATIM from Current File Contents.
- For brand new files that do not exist yet, use operation='write_file' and supply full_content.
- Write or update unit/integration tests covering the ticket's acceptance criteria.
- NEVER delete existing test assertions or add skip/xfail/noqa/type-ignore suppressions to force green builds.
- Never hardcode secrets or touch disallowed CI/config paths."""


def apply_edit_instructions(
    editor: SafeEditor,
    instructions: list[FileEditInstruction],
) -> tuple[list[str], list[str]]:
    """Apply structured FileEditInstruction items via SafeEditor.

    Returns (touched_files, non_fatal_edit_errors).
    """
    touched: list[str] = []
    errors: list[str] = []
    for inst in instructions:
        try:
            clean_rel = inst.path.replace("\\", "/").removeprefix("./").lstrip("/")
            abs_target = editor.repo_root / clean_rel
            if inst.operation == "write_file" or (
                not abs_target.exists() and not inst.search_block.strip()
            ):
                body = inst.full_content if inst.full_content else inst.replace_block
                res = editor.write_file(inst.path, body, overwrite=True)
            elif inst.full_content and not inst.search_block.strip():
                res = editor.write_file(inst.path, inst.full_content, overwrite=True)
            else:
                res = editor.search_replace(inst.path, inst.search_block, inst.replace_block)
            if res.file not in touched:
                touched.append(res.file)
        except EditOperationError as exc:
            errors.append(f"{inst.path}: {exc}")
    return touched, errors


def _collect_file_contexts(repo_root: Path, paths: list[str], max_lines: int = 3_000) -> str:
    blocks: list[str] = []
    seen: set[str] = set()
    for p in paths:
        norm = p.replace("\\", "/").removeprefix("./").lstrip("/")
        if norm in seen:
            continue
        seen.add(norm)
        abs_p = repo_root / norm
        if abs_p.is_file():
            try:
                lines = abs_p.read_text(encoding="utf-8", errors="replace").splitlines()
                clipped = "\n".join(lines[:max_lines])
                trunc = (
                    f"\n// ... ({len(lines) - max_lines} more lines)"
                    if len(lines) > max_lines
                    else ""
                )
                blocks.append(
                    f"### File: {norm} (total {len(lines)} lines)\n```\n{clipped}{trunc}\n```"
                )
            except OSError:
                continue
        else:
            blocks.append(
                f"### File: {norm} (DOES NOT EXIST YET — use operation='write_file' with full_content)"
            )
    return "\n\n".join(blocks)


class CoderAgent:
    """Generates surgical code and test edits, repairs test failures, and resolves review feedback."""

    def __init__(self, router: ModelRouter) -> None:
        self.router = router

    def implement_plan(
        self,
        *,
        repo_root: Path,
        spec: SeedSpec,
        plan: ExecutionPlan,
        codegraph: CodeGraph,
        editor: SafeEditor,
    ) -> tuple[CoderPatchBatch, list[str], list[str]]:
        target_paths = [fc.path for fc in plan.files_to_change]
        impact = codegraph.impact_analysis(target_paths)
        context_paths = [*target_paths, *impact.related_test_files[:4]]
        file_contexts = _collect_file_contexts(repo_root, context_paths)

        prompt = (
            f"SeedSpec:\n{spec.model_dump_json(indent=2)}\n\n"
            f"Approved Plan:\n{plan.to_markdown()}\n\n"
            f"Current File Contents:\n{file_contexts}\n\n"
            "Produce the minimal CoderPatchBatch implementing code and tests."
        )
        batch = self.router.generate_structured(
            role="coder",
            prompt=prompt,
            schema=CoderPatchBatch,
            system_prompt=f"{CODER_SYSTEM_PROMPT}\n\n{ponytail_system_directive()}",
        )
        touched, edit_errors = apply_edit_instructions(editor, batch.edits)
        return batch, touched, edit_errors

    def repair_failures(
        self,
        *,
        repo_root: Path,
        spec: SeedSpec,
        plan: ExecutionPlan,
        touched_files: list[str],
        verification_output: str,
        prior_attempts: list[str],
        editor: SafeEditor,
    ) -> tuple[CoderPatchBatch, list[str], list[str]]:
        planned = [fc.path for fc in plan.files_to_change]
        file_contexts = _collect_file_contexts(repo_root, [*touched_files, *planned])
        history_txt = (
            "\n".join(f"- Attempt {i}: {a}" for i, a in enumerate(prior_attempts, 1))
            or "(first repair)"
        )

        prompt = (
            f"Ticket Goal: {spec.goal}\n"
            f"Acceptance Criteria: {spec.acceptance_criteria}\n\n"
            f"Prior Repair Attempts:\n{history_txt}\n\n"
            f"Compressed Build/Lint/Test Failure Output:\n{verification_output}\n\n"
            f"Current File Contents:\n{file_contexts}\n\n"
            "Fix the root cause without weakening tests or suppressing linters. "
            "If genuinely unfixable without human input, populate give_up_reason."
        )
        batch = self.router.generate_structured(
            role="coder",
            prompt=prompt,
            schema=CoderPatchBatch,
            system_prompt=CODER_SYSTEM_PROMPT,
        )
        if batch.give_up_reason and not batch.edits:
            return batch, [], []
        touched, edit_errors = apply_edit_instructions(editor, batch.edits)
        return batch, touched, edit_errors

    def address_review_feedback(
        self,
        *,
        repo_root: Path,
        spec: SeedSpec,
        plan: ExecutionPlan | None,
        touched_files: list[str],
        feedback_items: list[str],
        current_diff: str,
        editor: SafeEditor,
    ) -> tuple[CoderPatchBatch, list[str], list[str]]:
        file_contexts = _collect_file_contexts(repo_root, touched_files)
        feedback_txt = "\n".join(f"- {item}" for item in feedback_items)
        plan_md = plan.to_markdown() if plan else "(PR review follow-up)"

        prompt = (
            f"Ticket: {spec.ticket_key} — {spec.title}\n"
            f"Acceptance Criteria: {spec.acceptance_criteria}\n\n"
            f"Plan:\n{plan_md}\n\n"
            f"Blocking Review Feedback to Resolve:\n{feedback_txt}\n\n"
            f"Current Diff:\n{current_diff[:24000]}\n\n"
            f"Current File Contents:\n{file_contexts}\n\n"
            "Produce surgical edits addressing every review item."
        )
        batch = self.router.generate_structured(
            role="coder",
            prompt=prompt,
            schema=CoderPatchBatch,
            system_prompt=CODER_SYSTEM_PROMPT,
        )
        touched, edit_errors = apply_edit_instructions(editor, batch.edits)
        return batch, touched, edit_errors
