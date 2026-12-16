"""PlannerAgent: Builds minimal YAGNI execution plans grounded in CodeGraph and Ponytail."""

from __future__ import annotations

import re
from pathlib import Path

from codev.agents.schemas import ExecutionPlan, SeedSpec
from codev.config.schema import CodevConfig
from codev.intelligence.codegraph import CodeGraph
from codev.models.router import ModelRouter
from codev.security.citadel import Citadel, GuardrailViolationError
from codev.tools.ponytail import evaluate_plan_minimalism, ponytail_system_directive

PLANNER_SYSTEM_PROMPT = """You are the Staff Architecture Planner of Codev.
Produce a concise, minimal, surgical ExecutionPlan for the given SeedSpec and CodeGraph context.
Follow a strict minimal-implementation mindset:
- Reuse existing functions, classes, and test patterns shown in CodeGraph.
- For action='modify', you MUST select exact existing file paths from 'All Repo Source Files' or 'All Repo Test Files' — NEVER guess or invent filenames like BillingService.java when the real file is InvoiceGenerationService.java.
- Avoid new files, abstractions, or dependencies unless genuinely required by the ticket.
- Identify which documentation/spec .md files must be updated to stay in sync.
- Respect all Citadel path allow/deny limits."""


def build_branch_name(prefix: str, ticket_key: str, title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    slug = slug[:36].rstrip("-") or "task"
    clean_prefix = prefix.strip("/ ") or "feature"
    return f"{clean_prefix}/{ticket_key.upper()}-{slug}"


class PlannerAgent:
    """Produces minimal implementation plans verified by Ponytail and Citadel."""

    def __init__(
        self,
        router: ModelRouter,
        config: CodevConfig | None = None,
        citadel: Citadel | None = None,
    ) -> None:
        self.router = router
        self.config = config or CodevConfig()
        self.citadel = citadel or Citadel(
            guardrails=self.config.guardrails,
            budgets=self.config.budgets,
        )

    def create_plan(
        self,
        spec: SeedSpec,
        codegraph: CodeGraph,
        *,
        human_revision_notes: str = "",
        previous_plan: ExecutionPlan | None = None,
    ) -> ExecutionPlan:
        branch_name = build_branch_name(
            self.config.workflow.branch_prefix,
            spec.ticket_key,
            spec.title,
        )
        self.citadel.validate_branch(branch_name)

        query_terms = [spec.title, spec.goal, *spec.acceptance_criteria]
        ranked_syms = codegraph.rank_symbols(query_terms, top_k=25)
        seed_files = list(dict.fromkeys(sym.file for sym, _ in ranked_syms[:12]))
        impact = codegraph.impact_analysis(seed_files) if seed_files else None

        skeletons = "\n\n".join(codegraph.get_file_skeleton(f) for f in seed_files[:12])
        ranked_summary = "\n".join(
            f"- {sym.file}:L{sym.start_line} `{sym.signature}` (score={score})"
            for sym, score in ranked_syms[:20]
        ) or "(no symbols indexed)"

        impact_summary = (
            f"Impacted files: {impact.impacted_files}\n"
            f"Mapped test files: {impact.related_test_files}\n"
            f"Co-changed/related docs: {impact.related_doc_files}"
            if impact
            else "No seed impact data."
        )

        revision_section = ""
        if human_revision_notes:
            sanitized_rev = self.citadel.sanitize_untrusted_text(
                human_revision_notes, source="human_plan_revision"
            )
            prev_md = previous_plan.to_markdown() if previous_plan else ""
            revision_section = (
                f"\n\nPrevious Plan:\n{prev_md}\n"
                f"Human Revision Feedback (MUST address):\n{sanitized_rev.clean_text}\n"
            )

        test_set = set(codegraph.test_files)
        all_src_files = sorted(f for f in codegraph.files if f not in test_set)

        prompt = (
            f"SeedSpec:\n{spec.model_dump_json(indent=2)}\n\n"
            f"Suggested Branch: {branch_name}\n\n"
            f"All Repo Source Files ({len(all_src_files)}):\n{all_src_files[:200]}\n\n"
            f"All Repo Test Files ({len(codegraph.test_files)}):\n{codegraph.test_files[:80]}\n\n"
            f"All Repo Doc Files ({len(codegraph.doc_files)}):\n{codegraph.doc_files[:40]}\n\n"
            f"Top Ranked CodeGraph Symbols:\n{ranked_summary}\n\n"
            f"Impact & Co-Change Analysis:\n{impact_summary}\n\n"
            f"Relevant File Skeletons:\n{skeletons}"
            f"{revision_section}"
        )

        system = f"{PLANNER_SYSTEM_PROMPT}\n\n{ponytail_system_directive()}"
        plan = self.router.generate_structured(
            role="planner",
            prompt=prompt,
            schema=ExecutionPlan,
            system_prompt=system,
        )
        plan.ticket_key = spec.ticket_key
        plan.branch_name = branch_name
        self.citadel.validate_branch(plan.branch_name)

        # Auto-heal hallucinated 'modify' paths when a single real sibling exists in the same package/dir
        known_repo_files = set(codegraph.files.keys()) | set(codegraph.doc_files)
        for fc in plan.files_to_change:
            norm_p = fc.path.replace("\\", "/").removeprefix("./").lstrip("/")
            fc.path = norm_p
            if fc.action == "modify" and norm_p not in known_repo_files:
                parent_dir = str(Path(norm_p).parent).replace("\\", "/")
                ext = Path(norm_p).suffix
                siblings = sorted(
                    kf
                    for kf in known_repo_files
                    if str(Path(kf).parent).replace("\\", "/") == parent_dir
                    and Path(kf).suffix == ext
                )
                if len(siblings) == 1:
                    fc.path = siblings[0]

        # Validate every planned file path against Citadel scope & budget limits
        all_planned_paths = [fc.path for fc in plan.files_to_change] + list(plan.spec_files_to_update)
        if len(set(all_planned_paths)) > self.config.budgets.max_files_changed:
            raise GuardrailViolationError(
                f"Plan touches {len(set(all_planned_paths))} files, exceeding max_files_changed "
                f"({self.config.budgets.max_files_changed})."
            )
        for p in all_planned_paths:
            allowed, reason = self.citadel.is_path_allowed(p)
            if not allowed:
                raise GuardrailViolationError(reason or f"Planned path disallowed: {p}")

        # Run Ponytail YAGNI minimalism & symbol-reuse audit
        ponytail_audit = evaluate_plan_minimalism(
            codegraph,
            proposed_new_files=[fc.path for fc in plan.files_to_change if fc.action == "create"],
            proposed_new_symbols=plan.new_symbols_proposed,
            proposed_new_dependencies=plan.new_dependencies_proposed,
            allow_new_dependencies=(
                self.config.guardrails.allow_new_dependencies or spec.requires_new_dependencies
            ),
        )
        if not ponytail_audit.approved:
            raise GuardrailViolationError("; ".join(ponytail_audit.warnings))

        for warn in ponytail_audit.warnings:
            if warn not in plan.ponytail_notes:
                plan.ponytail_notes.append(warn)
        for match in ponytail_audit.reusable_matches[:4]:
            note = f"Reusable candidate in codebase: `{match.symbol}` ({match.file}:L{match.line})"
            if note not in plan.ponytail_notes:
                plan.ponytail_notes.append(note)

        return plan

    def save_plan_artifacts(self, repo_root: Path, plan: ExecutionPlan) -> tuple[Path, Path]:
        """Persist plan.md and plan.json in .codev/runs/<TICKET>/."""
        run_dir = repo_root / self.config.workflow.artifacts_dir / plan.ticket_key
        run_dir.mkdir(parents=True, exist_ok=True)
        md_path = run_dir / "plan.md"
        json_path = run_dir / "plan.json"
        md_path.write_text(plan.to_markdown(), encoding="utf-8")
        json_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        return md_path, json_path
