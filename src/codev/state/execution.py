"""Phase 3 Execution Pipeline: Coder, Self-Repair, DocsSync, Fresh Reviewer, Delivery & /factory fix."""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING

from codev.agents.coder import CoderAgent
from codev.agents.docs_sync import DocsSyncAgent
from codev.agents.reviewer import ReviewerAgent
from codev.agents.schemas import ExecutionPlan, SeedSpec
from codev.config import ResolvedToolchain, detect_toolchain
from codev.intelligence.editor import SafeEditor
from codev.reporting import compose_pr_body, compose_stuck_report, write_run_report
from codev.tools.git_ops import GitWorkspace
from codev.tools.shell import SafeShellRunner

if TYPE_CHECKING:
    from codev.state.graph import CodevGraphState, CodevPipelineContext, RunStatus


def _failure_signature(output: str) -> str:
    """Compute stable hash of normalized failure lines to catch repeated identical errors."""
    normalized = re.sub(r"\b\d+\.\d+s\b", "", output)
    normalized = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", normalized)
    return hashlib.sha256(normalized.strip().encode("utf-8")).hexdigest()[:16]


def run_verification_suite(
    shell: SafeShellRunner,
    toolchain: ResolvedToolchain,
) -> tuple[bool, str]:
    """Run configured/auto-detected lint, typecheck, build, and test commands sequentially."""
    steps = [
        ("lint", toolchain.lint_cmd),
        ("typecheck", toolchain.typecheck_cmd),
        ("build", toolchain.build_cmd),
        ("test", toolchain.test_cmd),
    ]
    active_steps = [(label, cmd) for label, cmd in steps if cmd]
    if not active_steps:
        return True, "[verification] No build/lint/test commands configured; skipped."

    outputs: list[str] = []
    for label, cmd in active_steps:
        res = shell.run(cmd)
        outputs.append(f"=== {label}: `{cmd}` ===\n{res.sieved_output}")
        if res.exit_code != 0:
            return False, "\n\n".join(outputs)
    return True, "\n\n".join(outputs)


def run_execution_pipeline(
    ctx: CodevPipelineContext,
    state: CodevGraphState,
) -> CodevGraphState:
    """Execute code changes, bounded self-repair, doc sync, adversarial self-review, and PR delivery."""
    spec = SeedSpec.model_validate(state["seed_spec_dict"])
    plan = ExecutionPlan.model_validate(state["plan_dict"])
    dry_run = bool(state.get("dry_run", False))
    base_branch = state.get("base_branch") or "main"

    git_ws = GitWorkspace(
        ctx.repo_root,
        citadel=ctx.citadel,
        artifacts_dir=ctx.config.workflow.artifacts_dir,
    )
    editor = SafeEditor(ctx.repo_root, citadel=ctx.citadel)
    shell = SafeShellRunner(ctx.repo_root, citadel=ctx.citadel, ledger=ctx.ledger)
    coder = CoderAgent(ctx.router)
    docs_agent = DocsSyncAgent(ctx.router)
    reviewer = ReviewerAgent(ctx.router, citadel=ctx.citadel)
    toolchain = detect_toolchain(ctx.repo_root, ctx.config.toolchain)

    # 1. Checkout or create idempotent feature branch
    branch_name = plan.branch_name
    if git_ws.is_git_repo():
        git_ws.checkout_or_create_branch(branch_name, base_branch=base_branch)
    ctx.ledger.record_decision("execute", f"Checked out feature branch {branch_name}")

    # 2. Initial implementation
    attempts_log: list[str] = []
    initial_batch, touched, init_edit_errors = coder.implement_plan(
        repo_root=ctx.repo_root,
        spec=spec,
        plan=plan,
        codegraph=ctx.codegraph,
        editor=editor,
    )
    attempts_log.append(f"Initial implementation: {initial_batch.thought_summary}")

    # 3. Bounded Self-Repair Loop with repeated-failure circuit breaker
    max_repairs = ctx.config.workflow.max_repair_iterations
    repair_iter = 0
    seen_signatures: list[str] = []
    if init_edit_errors:
        passed = False
        ver_output = "Patch application errors (re-read exact file lines and retry):\n" + "\n".join(init_edit_errors)
    else:
        passed, ver_output = run_verification_suite(shell, toolchain)

    while not passed and repair_iter < max_repairs:
        sig = _failure_signature(ver_output)
        if seen_signatures and seen_signatures[-1] == sig:
            return _finalize_stuck(
                ctx=ctx,
                state=state,
                ticket_key=spec.ticket_key,
                branch_name=branch_name,
                reason="Identical build/test failure signature repeated twice consecutively (anti-thrash stop).",
                attempts=attempts_log,
                last_output=ver_output,
                repair_iterations=repair_iter,
                dry_run=dry_run,
            )
        seen_signatures.append(sig)
        repair_iter += 1

        repair_batch, newly_touched, rep_edit_errors = coder.repair_failures(
            repo_root=ctx.repo_root,
            spec=spec,
            plan=plan,
            touched_files=touched,
            verification_output=ver_output,
            prior_attempts=attempts_log,
            editor=editor,
        )
        for nf in newly_touched:
            if nf not in touched:
                touched.append(nf)
        attempts_log.append(f"Repair #{repair_iter}: {repair_batch.thought_summary}")

        if repair_batch.give_up_reason and not repair_batch.edits:
            return _finalize_stuck(
                ctx=ctx,
                state=state,
                ticket_key=spec.ticket_key,
                branch_name=branch_name,
                reason=f"Coder reported blocker: {repair_batch.give_up_reason}",
                attempts=attempts_log,
                last_output=ver_output,
                repair_iterations=repair_iter,
                dry_run=dry_run,
            )

        if rep_edit_errors:
            passed = False
            ver_output = "Patch application errors:\n" + "\n".join(rep_edit_errors)
        else:
            passed, ver_output = run_verification_suite(shell, toolchain)

    if not passed:
        return _finalize_stuck(
            ctx=ctx,
            state=state,
            ticket_key=spec.ticket_key,
            branch_name=branch_name,
            reason=f"Reached max_repair_iterations ({max_repairs}) with failing verification.",
            attempts=attempts_log,
            last_output=ver_output,
            repair_iterations=repair_iter,
            dry_run=dry_run,
        )

    # 4. Refresh CodeGraph and run Docs & Spec Sync
    ctx.refresh_codegraph()
    changed_files, unified_diff = (
        git_ws.changed_files_and_diff() if git_ws.is_git_repo() else (touched, "")
    )
    docs_updated, docs_summary = docs_agent.sync_docs(
        repo_root=ctx.repo_root,
        spec=spec,
        plan=plan,
        changed_files=changed_files,
        unified_diff=unified_diff,
        codegraph=ctx.codegraph,
        editor=editor,
    )
    if docs_updated:
        ctx.ledger.record_decision("docs_sync", f"Updated docs: {docs_updated}")
        changed_files, unified_diff = (
            git_ws.changed_files_and_diff()
            if git_ws.is_git_repo()
            else (list(dict.fromkeys([*touched, *docs_updated])), "")
        )

    # 5. Fresh-context Self-Review + Citadel Diff Integrity Bounce Loop
    max_bounces = ctx.config.workflow.max_review_bounces
    bounces = 0
    verdict, audit = reviewer.review(
        spec=spec,
        plan=plan,
        changed_files=changed_files,
        unified_diff=unified_diff,
        verification_summary=ver_output,
    )

    while not verdict.approved and bounces < max_bounces:
        # Hard secret leaks in diff stop immediately rather than bouncing
        if audit.secret_findings:
            blocked_state: CodevGraphState = {
                **state,
                "branch_name": branch_name,
                "changed_files": changed_files,
                "status": "BLOCKED_GUARDRAIL",
                "status_reason": f"Secret detected in diff: {audit.secret_findings[0].rule}",
            }
            md_rep, _ = write_run_report(
                repo_root=ctx.repo_root,
                artifacts_dir=ctx.config.workflow.artifacts_dir,
                ticket_key=spec.ticket_key,
                state=dict(blocked_state),
                ledger=ctx.ledger,
                citadel=ctx.citadel,
            )
            blocked_state["run_report_path"] = str(md_rep)
            return blocked_state

        bounces += 1
        ctx.ledger.record_decision(
            "self_review",
            f"Reviewer requested fixes (bounce #{bounces}): {verdict.blocking_issues}",
        )
        fb_batch, fb_touched, fb_edit_errors = coder.address_review_feedback(
            repo_root=ctx.repo_root,
            spec=spec,
            plan=plan,
            touched_files=changed_files,
            feedback_items=verdict.blocking_issues,
            current_diff=unified_diff,
            editor=editor,
        )
        attempts_log.append(f"Review bounce #{bounces}: {fb_batch.thought_summary}")
        for f in fb_touched:
            if f not in touched:
                touched.append(f)

        if fb_edit_errors:
            passed = False
            ver_output = "Patch application errors:\n" + "\n".join(fb_edit_errors)
        else:
            passed, ver_output = run_verification_suite(shell, toolchain)
        if not passed:
            return _finalize_stuck(
                ctx=ctx,
                state=state,
                ticket_key=spec.ticket_key,
                branch_name=branch_name,
                reason=f"Verification failed while addressing Reviewer feedback (bounce #{bounces}).",
                attempts=attempts_log,
                last_output=ver_output,
                repair_iterations=repair_iter,
                dry_run=dry_run,
            )

        changed_files, unified_diff = (
            git_ws.changed_files_and_diff() if git_ws.is_git_repo() else (touched, "")
        )
        verdict, audit = reviewer.review(
            spec=spec,
            plan=plan,
            changed_files=changed_files,
            unified_diff=unified_diff,
            verification_summary=ver_output,
        )

    if not audit.passed:
        return _finalize_stuck(
            ctx=ctx,
            state=state,
            ticket_key=spec.ticket_key,
            branch_name=branch_name,
            reason=f"Citadel diff audit blocked delivery: {'; '.join(audit.violations)}",
            attempts=attempts_log,
            last_output=ver_output,
            repair_iterations=repair_iter,
            dry_run=dry_run,
            override_status="BLOCKED_GUARDRAIL",
        )

    if not verdict.approved:
        # All builds/tests and Citadel guardrails passed; preserve work by opening PR with Reviewer caveats
        verdict.confidence_score = min(verdict.confidence_score, 70)
        ctx.ledger.record_decision(
            "self_review",
            f"Delivering test-passing PR after {bounces} review bounce(s) with {len(verdict.blocking_issues)} caveat(s) flagged for human review.",
        )

    # 6. Deliver (or write dry-run patch without remote side effects)
    run_dir = ctx.repo_root / ctx.config.workflow.artifacts_dir / spec.ticket_key
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "diff.patch").write_text(unified_diff, encoding="utf-8")

    ticket_url = str(state.get("ticket_dict", {}).get("url") or "")
    pr_body = compose_pr_body(
        spec=spec,
        ticket_url=ticket_url,
        plan=plan,
        changed_files=changed_files,
        docs_updated=docs_updated,
        docs_summary=docs_summary,
        verification_summary=ver_output,
        verdict=verdict,
    )
    (run_dir / "pr-body.md").write_text(pr_body, encoding="utf-8")

    pr_url = ""
    pr_number: int | None = None
    commit_sha = ""

    if not dry_run:
        if git_ws.is_git_repo():
            commit_type = "fix" if "bug" in str(state.get("ticket_dict", {}).get("issue_type", "")).lower() else "feat"
            commit_sha = git_ws.commit_changes(
                ticket_key=spec.ticket_key,
                summary=spec.title,
                commit_type=commit_type,
            )
            if git_ws.has_remote("origin"):
                git_ws.push_branch(branch_name, remote="origin")

        gh_repo = state.get("github_repo", "")
        if ctx.github is not None and gh_repo:
            pr_title = f"feat({spec.ticket_key}): {spec.title[:65]}"
            pr_info = ctx.github.upsert_pull_request(
                repo_full_name=gh_repo,
                head_branch=branch_name,
                base_branch=base_branch,
                title=pr_title,
                body=pr_body,
            )
            pr_url = pr_info.html_url
            pr_number = pr_info.number

        if ctx.jira is not None and pr_url:
            ctx.jira.post_comment(
                spec.ticket_key,
                f"✅ **Codev Opened Pull Request:** {pr_url}\n"
                f"- Branch: `{branch_name}`\n"
                f"- Self-Review Confidence: **{verdict.confidence_score}/100**",
            )
            if ctx.config.workflow.transition_jira_on_pr:
                ctx.jira.transition_issue(
                    spec.ticket_key,
                    ctx.config.workflow.transition_jira_on_pr,
                )

        ctx.notifier.notify(
            f"Codev PR Ready: {spec.ticket_key}",
            f"PR: {pr_url or branch_name} (Confidence: {verdict.confidence_score}/100)",
        )

    final_status: RunStatus = "DRY_RUN_COMPLETED" if dry_run else "COMPLETED"
    final_state: CodevGraphState = {
        **state,
        "status": final_status,
        "status_reason": "Dry-run patch and plan generated cleanly." if dry_run else "PR delivered cleanly.",
        "branch_name": branch_name,
        "changed_files": changed_files,
        "unified_diff": unified_diff,
        "repair_iterations": repair_iter,
        "test_passed": True,
        "last_verification_output": ver_output,
        "docs_updated": docs_updated,
        "docs_summary": docs_summary,
        "review_bounces": bounces,
        "review_verdict_dict": verdict.model_dump(),
        "pr_url": pr_url,
        "pr_number": pr_number,
        "commit_sha": commit_sha,
        "last_good_stage": "deliver",
    }
    md_report, _ = write_run_report(
        repo_root=ctx.repo_root,
        artifacts_dir=ctx.config.workflow.artifacts_dir,
        ticket_key=spec.ticket_key,
        state=dict(final_state),
        ledger=ctx.ledger,
        citadel=ctx.citadel,
    )
    final_state["run_report_path"] = str(md_report)
    return final_state


def _finalize_stuck(
    *,
    ctx: CodevPipelineContext,
    state: CodevGraphState,
    ticket_key: str,
    branch_name: str,
    reason: str,
    attempts: list[str],
    last_output: str,
    repair_iterations: int,
    dry_run: bool,
    override_status: RunStatus = "BLOCKED_STUCK",
) -> CodevGraphState:
    stuck_md = compose_stuck_report(
        ticket_key=ticket_key,
        reason=reason,
        attempts=attempts,
        last_output=last_output,
    )
    run_dir = ctx.repo_root / ctx.config.workflow.artifacts_dir / ticket_key.upper()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "stuck-report.md").write_text(ctx.citadel.redact_text(stuck_md), encoding="utf-8")

    if not dry_run and ctx.jira is not None:
        ctx.jira.post_comment(ticket_key, stuck_md)
    ctx.notifier.notify(f"Codev Blocked on {ticket_key}", reason)

    stuck_state: CodevGraphState = {
        **state,
        "status": override_status,
        "status_reason": reason,
        "branch_name": branch_name,
        "repair_iterations": repair_iterations,
        "test_passed": False,
        "last_verification_output": last_output,
    }
    md_report, _ = write_run_report(
        repo_root=ctx.repo_root,
        artifacts_dir=ctx.config.workflow.artifacts_dir,
        ticket_key=ticket_key,
        state=dict(stuck_state),
        ledger=ctx.ledger,
        citadel=ctx.citadel,
    )
    stuck_state["run_report_path"] = str(md_report)
    return stuck_state


def handle_pr_fix_command(
    ctx: CodevPipelineContext,
    *,
    github_repo: str,
    pr_number: int,
    ticket_key: str = "PR-FIX",
    branch_name: str | None = None,
    dry_run: bool = False,
) -> CodevGraphState:
    """Handle '/factory fix' on an existing PR: read review feedback, patch, verify, commit, reply."""
    if ctx.github is None:
        raise RuntimeError("GitHubClient is required for handle_pr_fix_command.")

    raw_comments = ctx.github.fetch_pr_review_comments(github_repo, pr_number)
    actionable = [
        c
        for c in raw_comments
        if c.body.strip() and not c.body.strip().lower().startswith(("/factory", "/codev"))
    ]
    if not actionable:
        return {
            "ticket_key": ticket_key,
            "status": "COMPLETED",
            "status_reason": "No actionable PR review comments found.",
        }

    feedback_items: list[str] = []
    target_paths: list[str] = []
    inline_comment_ids: list[int] = []
    for rc in actionable:
        san = ctx.citadel.sanitize_untrusted_text(rc.body, source=f"pr_comment:{rc.id}")
        loc = f"{rc.path}:L{rc.line} " if rc.path else ""
        feedback_items.append(f"[{rc.author}] {loc}{san.clean_text}")
        if rc.path and rc.path not in target_paths:
            target_paths.append(rc.path)
        if rc.path and rc.id:
            inline_comment_ids.append(rc.id)

    git_ws = GitWorkspace(
        ctx.repo_root,
        citadel=ctx.citadel,
        artifacts_dir=ctx.config.workflow.artifacts_dir,
    )
    if branch_name and git_ws.is_git_repo():
        git_ws.checkout_or_create_branch(branch_name)
    active_branch = branch_name or (git_ws.current_branch() if git_ws.is_git_repo() else "feature/pr-fix")
    ctx.citadel.validate_branch(active_branch)

    editor = SafeEditor(ctx.repo_root, citadel=ctx.citadel)
    shell = SafeShellRunner(ctx.repo_root, citadel=ctx.citadel, ledger=ctx.ledger)
    coder = CoderAgent(ctx.router)
    toolchain = detect_toolchain(ctx.repo_root, ctx.config.toolchain)

    # Fall back to ranked files from CodeGraph if review comments were general PR comments
    if not target_paths:
        ranked = ctx.codegraph.rank_symbols(feedback_items, top_k=5)
        target_paths = list(dict.fromkeys(sym.file for sym, _ in ranked))

    synthetic_spec = SeedSpec(
        ticket_key=ticket_key,
        title=f"Address PR #{pr_number} review feedback",
        goal="Resolve reviewer feedback cleanly while keeping all tests green.",
        acceptance_criteria=feedback_items,
    )
    _, current_diff = git_ws.changed_files_and_diff() if git_ws.is_git_repo() else ([], "")
    batch, touched, fix_edit_errors = coder.address_review_feedback(
        repo_root=ctx.repo_root,
        spec=synthetic_spec,
        plan=None,
        touched_files=target_paths,
        feedback_items=feedback_items,
        current_diff=current_diff,
        editor=editor,
    )

    if fix_edit_errors:
        passed = False
        ver_output = "Patch application errors:\n" + "\n".join(fix_edit_errors)
    else:
        passed, ver_output = run_verification_suite(shell, toolchain)
    repairs = 0
    while not passed and repairs < ctx.config.workflow.max_repair_iterations:
        repairs += 1
        _, more, more_err = coder.repair_failures(
            repo_root=ctx.repo_root,
            spec=synthetic_spec,
            plan=ExecutionPlan(
                ticket_key=ticket_key,
                branch_name=active_branch,
                summary="PR review fixes",
            ),
            touched_files=touched,
            verification_output=ver_output,
            prior_attempts=[batch.thought_summary],
            editor=editor,
        )
        for m in more:
            if m not in touched:
                touched.append(m)
        if more_err:
            passed = False
            ver_output = "Patch application errors:\n" + "\n".join(more_err)
        else:
            passed, ver_output = run_verification_suite(shell, toolchain)

    if not passed:
        return {
            "ticket_key": ticket_key,
            "branch_name": active_branch,
            "status": "BLOCKED_STUCK",
            "status_reason": "Failed verification while addressing PR review comments.",
            "last_verification_output": ver_output,
        }

    changed_files, unified_diff = (
        git_ws.changed_files_and_diff() if git_ws.is_git_repo() else (touched, "")
    )
    audit = ctx.citadel.audit_diff(changed_files, unified_diff)
    if not audit.passed:
        return {
            "ticket_key": ticket_key,
            "branch_name": active_branch,
            "status": "BLOCKED_GUARDRAIL",
            "status_reason": "; ".join(audit.violations),
        }

    commit_sha = ""
    if not dry_run:
        if git_ws.is_git_repo():
            commit_sha = git_ws.commit_changes(
                ticket_key=ticket_key,
                summary=f"address PR #{pr_number} review comments",
                commit_type="fix",
            )
            if git_ws.has_remote("origin"):
                git_ws.push_branch(active_branch, remote="origin")

        reply_msg = (
            f"✅ Addressed in commit `{commit_sha[:8] or 'HEAD'}`: {batch.thought_summary}\n"
            f"- Touched: {', '.join(f'`{f}`' for f in changed_files)}"
        )
        for cid in inline_comment_ids:
            ctx.github.reply_to_review_comment(github_repo, pr_number, cid, reply_msg)
        ctx.github.post_issue_comment(github_repo, pr_number, reply_msg)

    return {
        "ticket_key": ticket_key,
        "branch_name": active_branch,
        "changed_files": changed_files,
        "commit_sha": commit_sha,
        "pr_number": pr_number,
        "status": "DRY_RUN_COMPLETED" if dry_run else "COMPLETED",
        "status_reason": "PR review feedback resolved.",
    }
