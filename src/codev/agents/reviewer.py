"""ReviewerAgent: Adversarial fresh-context diff reviewer paired with Citadel integrity checks."""

from __future__ import annotations

from codev.agents.schemas import ExecutionPlan, ReviewVerdict, SeedSpec
from codev.models.router import ModelRouter
from codev.security.citadel import Citadel, DiffAuditReport
from codev.tools.ponytail import ponytail_system_directive

REVIEWER_SYSTEM_PROMPT = """You are the Independent Staff Code Reviewer of Codev.
You operate in a FRESH context window with zero loyalty to the Coder agent.
Critically verify the full git diff against:
1. Every Acceptance Criterion in SeedSpec.
2. The approved ExecutionPlan & Ponytail minimalism rules (no unnecessary abstractions or dead code; note that additional unit/integration test files or test configs needed to verify the feature ARE allowed).
3. Correctness, edge cases, error handling, test adequacy, and updated spec .md accuracy.
4. Citadel Diff Audit findings.
Focus blocking_issues ONLY on genuine functional bugs, security flaws, unmet acceptance criteria, or broken architecture—do not block delivery over minor style preferences.
Provide an honest confidence_score (0-100), assumptions, and open_questions."""


class ReviewerAgent:
    """Evaluates candidate diffs in a fresh context combined with deterministic Citadel checks."""

    def __init__(self, router: ModelRouter, citadel: Citadel | None = None) -> None:
        self.router = router
        self.citadel = citadel or Citadel()

    def review(
        self,
        *,
        spec: SeedSpec,
        plan: ExecutionPlan,
        changed_files: list[str],
        unified_diff: str,
        verification_summary: str,
    ) -> tuple[ReviewVerdict, DiffAuditReport]:
        audit = self.citadel.audit_diff(
            changed_files,
            unified_diff,
            ticket_allows_dependencies=spec.requires_new_dependencies,
        )

        prompt = (
            f"SeedSpec:\n{spec.model_dump_json(indent=2)}\n\n"
            f"Approved Plan:\n{plan.to_markdown()}\n\n"
            f"Verification Output:\n{verification_summary}\n\n"
            f"Citadel Deterministic Audit: passed={audit.passed}, violations={audit.violations}\n\n"
            f"Changed Files ({len(changed_files)}): {changed_files}\n\n"
            f"Full Git Unified Diff:\n{unified_diff[:32000]}"
        )
        verdict = self.router.generate_structured(
            role="reviewer",
            prompt=prompt,
            schema=ReviewVerdict,
            system_prompt=f"{REVIEWER_SYSTEM_PROMPT}\n\n{ponytail_system_directive()}",
        )

        # Deterministic Citadel violations ALWAYS override LLM optimism!
        if not audit.passed:
            verdict.approved = False
            for v in audit.violations:
                if v not in verdict.blocking_issues:
                    verdict.blocking_issues.insert(0, f"[Citadel] {v}")
            verdict.confidence_score = min(verdict.confidence_score, 35)

        return verdict, audit
