"""DocsSyncAgent: Finds and updates impacted spec, ADR, README, API doc, and CHANGELOG .md files."""

from __future__ import annotations

from pathlib import Path

from codev.agents.coder import _collect_file_contexts, apply_edit_instructions
from codev.agents.schemas import DocUpdateBatch, ExecutionPlan, SeedSpec
from codev.intelligence.codegraph import CodeGraph
from codev.intelligence.editor import SafeEditor
from codev.models.router import ModelRouter

DOCS_SYSTEM_PROMPT = """You are the Technical Documentation & Spec Maintainer of Codev.
Inspect the implemented git diff and candidate documentation/spec .md files.
Update ONLY sections whose documented behavior, flags, schemas, or APIs changed.
Keep edits accurate, minimal, and faithful to the existing document style.
If no documentation changes are needed, return an empty edits list."""


class DocsSyncAgent:
    """Synchronizes repository specs, ADRs, READMEs, and changelogs with code changes."""

    def __init__(self, router: ModelRouter) -> None:
        self.router = router

    def sync_docs(
        self,
        *,
        repo_root: Path,
        spec: SeedSpec,
        plan: ExecutionPlan,
        changed_files: list[str],
        unified_diff: str,
        codegraph: CodeGraph,
        editor: SafeEditor,
    ) -> tuple[list[str], str]:
        impact = codegraph.impact_analysis(changed_files)
        candidate_docs = list(
            dict.fromkeys([*plan.spec_files_to_update, *impact.related_doc_files])
        )
        if not candidate_docs:
            return [], "No impacted spec or documentation files detected."

        doc_contexts = _collect_file_contexts(repo_root, candidate_docs, max_lines=220)
        prompt = (
            f"Ticket: {spec.ticket_key} — {spec.title}\n"
            f"Goal: {spec.goal}\n"
            f"Acceptance Criteria: {spec.acceptance_criteria}\n\n"
            f"Code Diff Implemented:\n{unified_diff[:8000]}\n\n"
            f"Candidate Documentation / Spec Files:\n{doc_contexts}\n\n"
            "Update any spec or doc sections necessary to match the new behavior."
        )
        batch = self.router.generate_structured(
            role="coder",
            prompt=prompt,
            schema=DocUpdateBatch,
            system_prompt=DOCS_SYSTEM_PROMPT,
        )
        if not batch.edits:
            return [], batch.updated_summary or "Verified docs are already consistent."

        updated_files, _ = apply_edit_instructions(editor, batch.edits)
        return updated_files, batch.updated_summary or f"Updated {', '.join(updated_files)}."
