"""PR body, Stuck report, and Run Report (JSON + Markdown) artifact composers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from codev.agents.schemas import ExecutionPlan, ReviewVerdict, SeedSpec
from codev.observability import RunLedger
from codev.security.citadel import Citadel


def compose_pr_body(
    *,
    spec: SeedSpec,
    ticket_url: str,
    plan: ExecutionPlan,
    changed_files: list[str],
    docs_updated: list[str],
    docs_summary: str,
    verification_summary: str,
    verdict: ReviewVerdict,
) -> str:
    """Compose a thorough, reviewer-friendly GitHub Pull Request description."""
    ticket_link = f"[{spec.ticket_key}]({ticket_url})" if ticket_url else f"`{spec.ticket_key}`"
    files_md = "\n".join(f"- `{f}`" for f in changed_files) or "- *(none)*"
    docs_md = (
        "\n".join(f"- `{d}`" for d in docs_updated) + f"\n\n*Why updated:* {docs_summary}"
        if docs_updated
        else f"- {docs_summary or 'No spec or documentation updates needed.'}"
    )
    risks_md = "\n".join(f"- {r}" for r in plan.risks) or "- Low risk; covered by automated tests."
    assumptions_md = (
        "\n".join(f"- {a}" for a in verdict.assumptions) or "- None beyond explicit ticket criteria."
    )
    questions_md = (
        "\n".join(f"- {q}" for q in verdict.open_questions) or "- None."
    )
    plan_steps = "\n".join(
        f"- **`{fc.path}`** ({fc.action}): {fc.rationale}" for fc in plan.files_to_change
    )
    caveats_section = ""
    if not verdict.approved and verdict.blocking_issues:
        caveats_md = "\n".join(f"- {issue}" for issue in verdict.blocking_issues)
        caveats_section = (
            f"## ⚠️ Self-Review Caveats for Human Reviewer\n"
            f"Automated build, tests, and Citadel safety checks passed, though the AI Reviewer noted items for human inspection:\n"
            f"{caveats_md}\n\n"
        )

    return (
        f"## Summary\n"
        f"**Jira Ticket:** {ticket_link} — {spec.title}\n"
        f"**Self-Review Confidence:** **{verdict.confidence_score}/100**\n\n"
        f"{plan.summary.strip()}\n\n"
        f"{caveats_section}"
        f"## Implementation Plan\n"
        f"{plan_steps}\n\n"
        f"## Files Changed ({len(changed_files)})\n"
        f"{files_md}\n\n"
        f"## Documentation & Spec Updates\n"
        f"{docs_md}\n\n"
        f"## Verification & Test Results\n"
        f"```text\n{verification_summary.strip()[:2500]}\n```\n\n"
        f"## Risks\n"
        f"{risks_md}\n\n"
        f"## Assumptions & Open Questions\n"
        f"**Assumptions:**\n{assumptions_md}\n\n"
        f"**Open Questions / Uncertainties:**\n{questions_md}\n"
    )


def compose_stuck_report(
    *,
    ticket_key: str,
    reason: str,
    attempts: list[str],
    last_output: str,
) -> str:
    """Compose a clear 'I'm Stuck' diagnostic summary when self-repair or review caps are reached."""
    attempts_md = "\n".join(f"{i}. {a}" for i, a in enumerate(attempts, start=1)) or "1. Initial implementation attempt."
    return (
        f"## ⚠️ Codev Escalation: Stuck on `{ticket_key}`\n\n"
        f"**Reason:** {reason}\n\n"
        f"### What Was Tried\n"
        f"{attempts_md}\n\n"
        f"### Last Verification / Review Output\n"
        f"```text\n{last_output.strip()[:3000]}\n```\n"
    )


def write_run_report(
    *,
    repo_root: Path,
    artifacts_dir: str,
    ticket_key: str,
    state: dict[str, Any],
    ledger: RunLedger,
    citadel: Citadel | None = None,
) -> tuple[Path, Path]:
    """Write structured run-report.json and run-report.md workflow artifacts."""
    sec = citadel or Citadel()
    run_dir = repo_root / artifacts_dir / ticket_key.upper()
    run_dir.mkdir(parents=True, exist_ok=True)

    ledger_data = ledger.to_dict()
    report_payload = {
        "ticket_key": ticket_key.upper(),
        "status": state.get("status"),
        "status_reason": state.get("status_reason", ""),
        "branch_name": state.get("branch_name", ""),
        "pr_url": state.get("pr_url", ""),
        "changed_files": state.get("changed_files", []),
        "docs_updated": state.get("docs_updated", []),
        "repair_iterations": state.get("repair_iterations", 0),
        "review_bounces": state.get("review_bounces", 0),
        "review_verdict": state.get("review_verdict_dict", {}),
        "telemetry": ledger_data,
    }

    json_path = run_dir / "run-report.json"
    md_path = run_dir / "run-report.md"

    safe_json = sec.redact_text(json.dumps(report_payload, indent=2, default=str))
    json_path.write_text(safe_json, encoding="utf-8")

    totals = ledger_data["totals"]
    cmds_md = "\n".join(
        f"- `{c['command']}` → exit `{c['exit_code']}` ({c['duration_ms']} ms, {c['raw_chars']}→{c['compressed_chars']} chars)"
        for c in ledger_data["commands"]
    ) or "- *(none)*"
    decisions_md = "\n".join(
        f"- **[{d['stage']}]** {d['summary']}" for d in ledger_data["decisions"]
    ) or "- *(none)*"

    md_body = (
        f"# Codev Run Report: `{ticket_key.upper()}`\n\n"
        f"- **Final Status:** `{state.get('status')}`\n"
        f"- **Status Detail:** {state.get('status_reason') or 'Completed'}\n"
        f"- **Branch:** `{state.get('branch_name') or 'N/A'}`\n"
        f"- **Pull Request:** {state.get('pr_url') or 'N/A (dry-run or not opened)'}\n"
        f"- **Tokens Used:** `{totals['total_tokens']}` (`{totals['input_tokens']}` in / `{totals['output_tokens']}` out)\n"
        f"- **Estimated Cost:** `${totals['cost_usd']:.4f}`\n"
        f"- **Elapsed Time:** `{ledger_data['elapsed_seconds']}s`\n\n"
        f"## Stage Decisions\n{decisions_md}\n\n"
        f"## Commands Executed\n{cmds_md}\n"
    )
    md_path.write_text(sec.redact_text(md_body), encoding="utf-8")
    return md_path, json_path
