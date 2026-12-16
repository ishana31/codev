"""CoderAgent: Implements plans, repairs failing builds/tests, and addresses review feedback."""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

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


def _discover_referenced_files(repo_root: Path, texts: list[str], limit: int = 8) -> list[str]:
    """Find real repository files whose path or basename is mentioned in error/attempt logs."""
    combined = "\n".join(texts)
    if not combined.strip():
        return []
    candidates = set(
        re.findall(
            r"\b(?:[A-Za-z0-9_\-]+/)*[A-Za-z0-9_\-]+\.(?:java|py|ts|tsx|js|go|rs|kt|html|yml|yaml|xml|md)\b",
            combined,
        )
    )
    if not candidates:
        return []

    by_basename: dict[str, list[str]] = {}
    all_rel: set[str] = set()
    for p in repo_root.rglob("*"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(repo_root).parts
        if any(part.startswith(".") or part in {"target", "node_modules", "build", "dist", ".venv"} for part in rel_parts):
            continue
        rel = PurePosixPath(*rel_parts).as_posix()
        all_rel.add(rel)
        by_basename.setdefault(p.name, []).append(rel)

    found: list[str] = []
    for cand in sorted(candidates):
        norm = cand.replace("\\", "/").removeprefix("./").lstrip("/")
        if norm in all_rel and norm not in found:
            found.append(norm)
        else:
            bname = PurePosixPath(norm).name
            for match in by_basename.get(bname, []):
                if match not in found:
                    found.append(match)
        if len(found) >= limit:
            break
    return found


def _collect_file_contexts(repo_root: Path, paths: list[str], max_lines: int = 3_000) -> str:
    blocks: list[str] = []
    seen: set[str] = set()

    def _append_existing(norm_rel: str, abs_file: Path) -> None:
        if norm_rel in seen:
            return
        seen.add(norm_rel)
        try:
            lines = abs_file.read_text(encoding="utf-8", errors="replace").splitlines()
            clipped = "\n".join(lines[:max_lines])
            trunc = (
                f"\n// ... ({len(lines) - max_lines} more lines)"
                if len(lines) > max_lines
                else ""
            )
            blocks.append(
                f"### File: {norm_rel} (total {len(lines)} lines)\n```\n{clipped}{trunc}\n```"
            )
        except OSError:
            return

    for p in paths:
        norm = p.replace("\\", "/").removeprefix("./").lstrip("/")
        if norm in seen:
            continue
        abs_p = repo_root / norm
        if abs_p.is_file():
            _append_existing(norm, abs_p)
        else:
            seen.add(norm)
            blocks.append(
                f"### File: {norm} (DOES NOT EXIST YET — use operation='write_file' with full_content, or edit an existing sibling file below)"
            )
            # Auto-include up to 4 existing sibling files in the same directory so Coder sees real class names
            if abs_p.parent.is_dir():
                for sib in sorted(abs_p.parent.iterdir())[:4]:
                    if sib.is_file():
                        sib_rel = PurePosixPath(*sib.relative_to(repo_root).parts).as_posix()
                        _append_existing(sib_rel, sib)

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
        ranked_extra = [
            sym.file
            for sym, _ in codegraph.rank_symbols(
                [spec.title, spec.goal, *spec.acceptance_criteria], top_k=10
            )
        ]

        # For large multi-module Epics (>6 files), implement in ordered batches of 5 files
        # so every file receives full LLM attention and zero output-token truncation.
        if len(plan.files_to_change) <= 6:
            context_paths = [*target_paths, *ranked_extra[:6], *impact.related_test_files[:4]]
            file_contexts = _collect_file_contexts(repo_root, context_paths)
            prompt = (
                f"SeedSpec:\n{spec.model_dump_json(indent=2)}\n\n"
                f"Approved Plan:\n{plan.to_markdown()}\n\n"
                f"Current File Contents:\n{file_contexts}\n\n"
                "Produce the CoderPatchBatch implementing code and tests."
            )
            batch = self.router.generate_structured(
                role="coder",
                prompt=prompt,
                schema=CoderPatchBatch,
                system_prompt=f"{CODER_SYSTEM_PROMPT}\n\n{ponytail_system_directive()}",
            )
            touched, edit_errors = apply_edit_instructions(editor, batch.edits)
            return batch, touched, edit_errors

        chunk_size = 5
        all_touched: list[str] = []
        all_errors: list[str] = []
        summaries: list[str] = []
        all_edits: list[FileEditInstruction] = []
        total_chunks = (len(plan.files_to_change) + chunk_size - 1) // chunk_size

        for idx in range(0, len(plan.files_to_change), chunk_size):
            chunk_num = (idx // chunk_size) + 1
            chunk_items = plan.files_to_change[idx : idx + chunk_size]
            chunk_paths = [fc.path for fc in chunk_items]
            # Include already-touched files + current chunk files + related tests for full type consistency
            context_paths = [*chunk_paths, *all_touched[-6:], *impact.related_test_files[:3]]
            file_contexts = _collect_file_contexts(repo_root, context_paths)
            chunk_focus = "\n".join(
                f"- `{fc.path}` ({fc.action}): {fc.rationale}" for fc in chunk_items
            )
            prompt = (
                f"SeedSpec:\n{spec.model_dump_json(indent=2)}\n\n"
                f"Full Approved Plan:\n{plan.to_markdown()}\n\n"
                f"CURRENT BATCH ({chunk_num} of {total_chunks}) — Implement ONLY these files in this step:\n"
                f"{chunk_focus}\n\n"
                f"Previously Touched Files in Earlier Batches: {all_touched}\n\n"
                f"Current File Contents on Disk:\n{file_contexts}\n\n"
                "Produce the CoderPatchBatch for the CURRENT BATCH files."
            )
            sub_batch = self.router.generate_structured(
                role="coder",
                prompt=prompt,
                schema=CoderPatchBatch,
                system_prompt=f"{CODER_SYSTEM_PROMPT}\n\n{ponytail_system_directive()}",
            )
            summaries.append(f"[Batch {chunk_num}/{total_chunks}] {sub_batch.thought_summary}")
            all_edits.extend(sub_batch.edits)
            sub_touched, sub_errors = apply_edit_instructions(editor, sub_batch.edits)
            for st in sub_touched:
                if st not in all_touched:
                    all_touched.append(st)
            all_errors.extend(sub_errors)

        combined = CoderPatchBatch(
            thought_summary=" | ".join(summaries),
            edits=all_edits,
        )
        return combined, all_touched, all_errors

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
        referenced = _discover_referenced_files(
            repo_root, [verification_output, *prior_attempts]
        )
        file_contexts = _collect_file_contexts(
            repo_root, [*touched_files, *planned, *referenced]
        )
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
        referenced = _discover_referenced_files(repo_root, [*feedback_items, current_diff])
        file_contexts = _collect_file_contexts(repo_root, [*touched_files, *referenced])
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
