"""Explicit LangGraph StateGraph orchestrating Codev stages, guardrails, and resumability."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from codev.agents.ouroboros import OuroborosAgent
from codev.agents.planner import PlannerAgent
from codev.agents.schemas import ExecutionPlan, ReviewVerdict, SeedSpec
from codev.config import CodevConfig, detect_toolchain
from codev.integrations.github import GitHubClient
from codev.integrations.jira import JiraClient, JiraComment, JiraLinkedIssue, JiraTicket
from codev.integrations.notifications import Notifier
from codev.intelligence.codegraph import CodeGraph
from codev.models.router import ModelRouter
from codev.observability import BudgetExceededError, RunLedger
from codev.security import Citadel, GuardrailViolationError, check_repo_ticket_affinity
from codev.state.checkpoint import RunCheckpointStore

RunStatus = Literal[
    "INITIALIZED",
    "ABORTED_UNAUTHORIZED",
    "ABORTED_REPO_MISMATCH",
    "WAITING_FOR_CLARIFICATION",
    "WAITING_FOR_PLAN_APPROVAL",
    "READY_FOR_EXECUTION",
    "COMPLETED",
    "DRY_RUN_COMPLETED",
    "BLOCKED_STUCK",
    "BLOCKED_GUARDRAIL",
    "BLOCKED_BUDGET",
]


class CodevGraphState(TypedDict, total=False):
    ticket_key: str
    entry_stage: str
    last_good_stage: str
    status: RunStatus
    status_reason: str
    dry_run: bool
    auto_approve_plan: bool
    force_plan_pause: bool
    post_plan_to_jira: bool
    plan_approved: bool
    human_revision_notes: str
    trigger_actor: str
    approver_actor: str
    github_repo: str
    trigger_issue_number: int | None
    base_branch: str
    ticket_dict: dict[str, Any]
    affinity_reasons: list[str]
    toolchain_dict: dict[str, Any]
    codegraph_stats: dict[str, Any]
    seed_spec_dict: dict[str, Any]
    plan_dict: dict[str, Any]
    plan_markdown_path: str
    # Phase 3 execution & delivery fields
    branch_name: str
    changed_files: list[str]
    unified_diff: str
    repair_iterations: int
    test_passed: bool
    last_verification_output: str
    docs_updated: list[str]
    docs_summary: str
    review_bounces: int
    review_verdict_dict: dict[str, Any]
    pr_url: str
    pr_number: int | None
    commit_sha: str
    ledger_dict: dict[str, Any]
    run_report_path: str


ExecutionHook = Callable[["CodevPipelineContext", CodevGraphState], CodevGraphState]


def _rehydrate_ticket(data: dict[str, Any]) -> JiraTicket:
    comments = [JiraComment(**c) for c in data.get("comments", [])]
    links = [JiraLinkedIssue(**lnk) for lnk in data.get("linked_issues", [])]
    return JiraTicket(
        key=str(data["key"]),
        project_key=str(data["project_key"]),
        summary=str(data["summary"]),
        description=str(data["description"]),
        status=str(data.get("status", "Open")),
        issue_type=str(data.get("issue_type", "Task")),
        labels=list(data.get("labels", [])),
        components=list(data.get("components", [])),
        comments=comments,
        linked_issues=links,
        url=str(data.get("url", "")),
    )


class CodevPipelineContext:
    """Shared runtime dependencies injected into LangGraph nodes."""

    def __init__(
        self,
        *,
        repo_root: Path,
        config: CodevConfig | None = None,
        router: ModelRouter | None = None,
        jira: JiraClient | None = None,
        github: GitHubClient | None = None,
        notifier: Notifier | None = None,
        citadel: Citadel | None = None,
        ledger: RunLedger | None = None,
        execution_hook: ExecutionHook | None = None,
        enable_execution: bool = True,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.config = config or CodevConfig.load(self.repo_root)
        self.ledger = ledger or (
            router.ledger if router is not None else RunLedger(self.config.budgets)
        )
        if router is not None:
            router.ledger = self.ledger
        self.citadel = citadel or Citadel(
            guardrails=self.config.guardrails,
            budgets=self.config.budgets,
        )
        self.router = router or ModelRouter(config=self.config.models, ledger=self.ledger)
        self.jira = jira
        self.github = github
        self.notifier = notifier or Notifier(self.config.notifications, citadel=self.citadel)
        self.checkpoints = RunCheckpointStore(self.repo_root, self.config.workflow.artifacts_dir)
        self.ouroboros = OuroborosAgent(self.router, citadel=self.citadel)
        self.planner = PlannerAgent(self.router, config=self.config, citadel=self.citadel)
        if execution_hook is not None:
            self.execution_hook: ExecutionHook | None = execution_hook
        elif enable_execution:
            from codev.state.execution import run_execution_pipeline

            self.execution_hook = run_execution_pipeline
        else:
            self.execution_hook = None
        self._codegraph: CodeGraph | None = None

    @property
    def codegraph(self) -> CodeGraph:
        if self._codegraph is None:
            self._codegraph = CodeGraph.build(
                self.repo_root,
                scip_index_path=self.config.toolchain.scip_index_path,
                doc_globs=self.config.workflow.docs_paths,
            )
        return self._codegraph

    def refresh_codegraph(self) -> CodeGraph:
        self._codegraph = None
        return self.codegraph


def build_codev_state_graph(ctx: CodevPipelineContext) -> Any:
    """Compile the explicit LangGraph state machine with conditional routing and checkpoints."""
    workflow = StateGraph(CodevGraphState)

    def route_entry(state: CodevGraphState) -> str:
        entry = state.get("entry_stage", "ingest")
        if entry in {"plan", "revise"}:
            return "plan_changes"
        if entry == "human_gate":
            return "human_plan_gate"
        if entry == "execute":
            return "execute_stage"
        return "ingest_and_guard"

    def ingest_and_guard(state: CodevGraphState) -> CodevGraphState:
        ticket_key = state["ticket_key"].strip().upper()
        toolchain = detect_toolchain(ctx.repo_root, ctx.config.toolchain)
        cg = ctx.codegraph

        if state.get("ticket_dict"):
            ticket = _rehydrate_ticket(state["ticket_dict"])
        else:
            if ctx.jira is None:
                raise RuntimeError("JiraClient is required when ticket_dict is not pre-populated.")
            ticket = ctx.jira.fetch_ticket(ticket_key)

        verdict = check_repo_ticket_affinity(
            ticket=ticket,
            codegraph=cg,
            project_cfg=ctx.config.project,
            github_repo_full_name=state.get("github_repo") or None,
        )
        ctx.ledger.record_decision(
            "ingest_and_guard",
            f"Repo affinity matched={verdict.matched}",
            reasons=verdict.reasons,
        )

        updates: CodevGraphState = {
            **state,
            "ticket_key": ticket.key,
            "ticket_dict": asdict(ticket),
            "affinity_reasons": verdict.reasons,
            "toolchain_dict": asdict(toolchain),
            "codegraph_stats": cg.summary_stats(),
        }

        if not verdict.matched:
            reason_msg = "; ".join(verdict.reasons)
            updates["status"] = "ABORTED_REPO_MISMATCH"
            updates["status_reason"] = reason_msg
            if not state.get("dry_run") and ctx.jira is not None:
                ctx.jira.post_comment(
                    ticket.key,
                    f"🛑 **Codev Guardrail Stop (`{ticket.key}`)**\n\n"
                    f"Ticket does not match target repository `{state.get('github_repo') or ctx.repo_root.name}`:\n"
                    f"- {reason_msg}",
                )
            ctx.checkpoints.save(ticket.key, dict(updates))
            return updates

        updates["last_good_stage"] = "ingest_and_guard"
        ctx.checkpoints.save(ticket.key, dict(updates))
        return updates

    def after_ingest(state: CodevGraphState) -> str:
        if state.get("status") == "ABORTED_REPO_MISMATCH":
            return END
        return "ouroboros_spec"

    def ouroboros_spec(state: CodevGraphState) -> CodevGraphState:
        ticket = _rehydrate_ticket(state["ticket_dict"])
        spec: SeedSpec = ctx.ouroboros.analyze_ticket(ticket)
        updates: CodevGraphState = {
            **state,
            "seed_spec_dict": spec.model_dump(),
        }

        if ctx.ouroboros.needs_clarification(spec, ctx.config.workflow.ambiguity_threshold):
            comment = ctx.ouroboros.format_clarification_comment(spec)
            if not state.get("dry_run") and ctx.jira is not None:
                ctx.jira.post_comment(ticket.key, comment)
            issue_num = state.get("trigger_issue_number")
            if (
                not state.get("dry_run")
                and ctx.github is not None
                and state.get("github_repo")
                and issue_num is not None
            ):
                ctx.github.post_issue_comment(
                    state["github_repo"],
                    issue_num,
                    comment,
                )
            ctx.notifier.notify(
                f"Codev Needs Clarification: {ticket.key}",
                f"Ambiguity score {spec.ambiguity_score:.2f}; posted clarifying questions to Jira.",
            )
            updates["status"] = "WAITING_FOR_CLARIFICATION"
            updates["status_reason"] = (
                f"Ambiguity score {spec.ambiguity_score:.2f} exceeded threshold "
                f"{ctx.config.workflow.ambiguity_threshold:.2f} or contained contradictions."
            )
            updates["last_good_stage"] = "ouroboros_spec"
            ctx.checkpoints.save(ticket.key, dict(updates))
            return updates

        updates["last_good_stage"] = "ouroboros_spec"
        ctx.checkpoints.save(ticket.key, dict(updates))
        return updates

    def after_ouroboros(state: CodevGraphState) -> str:
        if state.get("status") == "WAITING_FOR_CLARIFICATION":
            return END
        return "plan_changes"

    def plan_changes(state: CodevGraphState) -> CodevGraphState:
        spec = SeedSpec.model_validate(state["seed_spec_dict"])
        prev_plan = (
            ExecutionPlan.model_validate(state["plan_dict"]) if state.get("plan_dict") else None
        )
        plan = ctx.planner.create_plan(
            spec,
            ctx.codegraph,
            human_revision_notes=state.get("human_revision_notes", ""),
            previous_plan=prev_plan,
        )
        md_path, _ = ctx.planner.save_plan_artifacts(ctx.repo_root, plan)
        ctx.ledger.record_decision(
            "plan_changes",
            f"Generated minimal plan touching {len(plan.files_to_change)} files on {plan.branch_name}",
        )

        updates: CodevGraphState = {
            **state,
            "plan_dict": plan.model_dump(),
            "plan_markdown_path": str(md_path),
            "branch_name": plan.branch_name,
            "human_revision_notes": "",
            "last_good_stage": "plan_changes",
        }
        ctx.checkpoints.save(spec.ticket_key, dict(updates))
        return updates

    def human_plan_gate(state: CodevGraphState) -> CodevGraphState:
        plan = ExecutionPlan.model_validate(state["plan_dict"])
        require_approval = bool(state.get("force_plan_pause", False)) or (
            ctx.config.workflow.require_plan_approval and not state.get("auto_approve_plan", False)
        )
        already_approved = bool(state.get("plan_approved", False)) and not state.get(
            "force_plan_pause", False
        )

        if require_approval and not already_approved:
            actor_hint = state.get("trigger_actor") or "the workflow requester"
            gate_comment = (
                f"{plan.to_markdown()}\n---\n"
                f"⏸️ **Awaiting Plan Review** (requested by @{actor_hint})\n"
                f"- Approve the **`codev-plan-approval`** deployment gate in GitHub Actions, OR\n"
                f"- Reply `/factory approve {plan.ticket_key}` to start implementation, OR\n"
                f"- Reply `/factory revise <feedback>` to adjust the plan."
            )
            issue_num = state.get("trigger_issue_number")
            if (
                not state.get("dry_run")
                and ctx.github is not None
                and state.get("github_repo")
                and issue_num is not None
            ):
                ctx.github.post_issue_comment(
                    state["github_repo"],
                    issue_num,
                    gate_comment,
                )
            should_post_jira = bool(
                ctx.config.workflow.post_plan_to_jira or state.get("post_plan_to_jira", False)
            )
            if should_post_jira and not state.get("dry_run") and ctx.jira is not None:
                ctx.jira.post_comment(
                    plan.ticket_key,
                    f"📋 **Codev Implementation Plan Ready for Review (`{plan.ticket_key}`)**\n\n"
                    f"{plan.to_markdown()}\n"
                    f"Approve the plan in GitHub Actions to begin implementation.",
                )
            updates: CodevGraphState = {
                **state,
                "force_plan_pause": False,
                "status": "WAITING_FOR_PLAN_APPROVAL",
                "status_reason": "Paused cleanly awaiting human review of plan.md.",
                "last_good_stage": "human_plan_gate",
                "ledger_dict": ctx.ledger.to_dict(),
            }
            ctx.checkpoints.save(plan.ticket_key, dict(updates))
            return updates

        updates = {
            **state,
            "plan_approved": True,
            "last_good_stage": "human_plan_gate",
        }
        ctx.checkpoints.save(plan.ticket_key, dict(updates))
        return updates

    def after_human_gate(state: CodevGraphState) -> str:
        if state.get("status") == "WAITING_FOR_PLAN_APPROVAL":
            return END
        return "execute_stage"

    def execute_stage(state: CodevGraphState) -> CodevGraphState:
        if ctx.execution_hook is not None:
            result_state = ctx.execution_hook(ctx, state)
            ctx.checkpoints.save(state["ticket_key"], dict(result_state))
            return result_state

        # Default when running planning-only graph (Phase 2 standalone)
        updates: CodevGraphState = {
            **state,
            "status": "READY_FOR_EXECUTION",
            "status_reason": "Plan approved and ready for Coder execution.",
            "last_good_stage": "execute_stage",
        }
        ctx.checkpoints.save(state["ticket_key"], dict(updates))
        return updates

    workflow.add_node("ingest_and_guard", ingest_and_guard)
    workflow.add_node("ouroboros_spec", ouroboros_spec)
    workflow.add_node("plan_changes", plan_changes)
    workflow.add_node("human_plan_gate", human_plan_gate)
    workflow.add_node("execute_stage", execute_stage)

    workflow.add_conditional_edges(
        START,
        route_entry,
        {
            "ingest_and_guard": "ingest_and_guard",
            "plan_changes": "plan_changes",
            "human_plan_gate": "human_plan_gate",
            "execute_stage": "execute_stage",
        },
    )
    workflow.add_conditional_edges(
        "ingest_and_guard",
        after_ingest,
        {"ouroboros_spec": "ouroboros_spec", END: END},
    )
    workflow.add_conditional_edges(
        "ouroboros_spec",
        after_ouroboros,
        {"plan_changes": "plan_changes", END: END},
    )
    workflow.add_edge("plan_changes", "human_plan_gate")
    workflow.add_conditional_edges(
        "human_plan_gate",
        after_human_gate,
        {"execute_stage": "execute_stage", END: END},
    )
    workflow.add_edge("execute_stage", END)

    return workflow.compile()


class CodevOrchestrator:
    """High-level runner wrapping the compiled LangGraph workflow with resume & guardrail handling."""

    def __init__(self, ctx: CodevPipelineContext) -> None:
        self.ctx = ctx
        self.compiled_graph = build_codev_state_graph(ctx)

    def start_run(
        self,
        ticket_key: str,
        *,
        dry_run: bool = False,
        auto_approve_plan: bool = False,
        plan_only: bool = False,
        post_plan_to_jira: bool = False,
        trigger_actor: str = "",
        github_repo: str = "",
        trigger_issue_number: int | None = None,
        base_branch: str = "main",
        preloaded_ticket: JiraTicket | None = None,
    ) -> CodevGraphState:
        initial: CodevGraphState = {
            "ticket_key": ticket_key.strip().upper(),
            "entry_stage": "ingest",
            "status": "INITIALIZED",
            "status_reason": "",
            "dry_run": dry_run,
            "auto_approve_plan": auto_approve_plan and not plan_only,
            "force_plan_pause": plan_only,
            "post_plan_to_jira": post_plan_to_jira,
            "plan_approved": auto_approve_plan and not plan_only,
            "trigger_actor": trigger_actor,
            "github_repo": github_repo,
            "trigger_issue_number": trigger_issue_number,
            "base_branch": base_branch,
        }
        if preloaded_ticket is not None:
            initial["ticket_dict"] = asdict(preloaded_ticket)
        return self._invoke_safely(initial)

    def resume_run(
        self,
        ticket_key: str,
        *,
        action: Literal["approve", "revise", "retry"] = "approve",
        actor: str = "",
        revision_notes: str = "",
        trusted_env_approval: bool = False,
    ) -> CodevGraphState:
        key = ticket_key.strip().upper()
        saved = self.ctx.checkpoints.load(key)
        if saved is None:
            raise RuntimeError(f"No saved checkpoint found for ticket '{key}'.")

        state: CodevGraphState = CodevGraphState(**saved)  # type: ignore[typeddict-item]
        if state.get("ledger_dict"):
            self.ctx.ledger.restore_from_dict(state["ledger_dict"])

        # Verify actor authorization on approve/revise (unless already enforced by GitHub Environment gate)
        expected_triggerer = state.get("trigger_actor", "").strip()
        if (
            not trusted_env_approval
            and action in {"approve", "revise"}
            and expected_triggerer
            and actor
        ):
            authorized = actor.lower() == expected_triggerer.lower()
            if (
                not authorized
                and self.ctx.github is not None
                and state.get("github_repo")
            ):
                authorized = self.ctx.github.has_write_access(state["github_repo"], actor)
            if not authorized:
                denied_state: CodevGraphState = {
                    **state,
                    "status": "ABORTED_UNAUTHORIZED",
                    "status_reason": (
                        f"Actor '{actor}' is not authorized to {action} plan triggered by "
                        f"'{expected_triggerer}'."
                    ),
                }
                return denied_state

        if action == "approve":
            state["approver_actor"] = actor
            state["plan_approved"] = True
            state["entry_stage"] = "human_gate"
            state["status"] = "INITIALIZED"
        elif action == "revise":
            state["human_revision_notes"] = revision_notes
            state["plan_approved"] = False
            state["entry_stage"] = "revise"
            state["status"] = "INITIALIZED"
        else:
            last = state.get("last_good_stage", "")
            if last in {"human_plan_gate", "execute_stage"} and state.get("plan_approved"):
                state["entry_stage"] = "execute"
            elif last == "ouroboros_spec":
                state["entry_stage"] = "plan"
            else:
                state["entry_stage"] = "ingest"
            state["status"] = "INITIALIZED"

        return self._invoke_safely(state)

    def _invoke_safely(self, state: CodevGraphState) -> CodevGraphState:
        try:
            result: CodevGraphState = self.compiled_graph.invoke(state)
            return result
        except GuardrailViolationError as exc:
            blocked: CodevGraphState = {
                **state,
                "status": "BLOCKED_GUARDRAIL",
                "status_reason": str(exc),
            }
            self.ctx.checkpoints.save(state["ticket_key"], dict(blocked))
            self.ctx.notifier.notify(
                f"Codev Guardrail Blocked: {state['ticket_key']}",
                str(exc),
            )
            return blocked
        except BudgetExceededError as exc:
            over_budget: CodevGraphState = {
                **state,
                "status": "BLOCKED_BUDGET",
                "status_reason": str(exc),
            }
            self.ctx.checkpoints.save(state["ticket_key"], dict(over_budget))
            self.ctx.notifier.notify(
                f"Codev Budget Exceeded: {state['ticket_key']}",
                str(exc),
            )
            return over_budget


__all__ = [
    "CodevGraphState",
    "CodevOrchestrator",
    "CodevPipelineContext",
    "ExecutionPlan",
    "ReviewVerdict",
    "RunStatus",
    "SeedSpec",
    "build_codev_state_graph",
]
