"""Phase 2 integration tests: Mocked Jira/GitHub HTTP, MCP servers, Affinity Guard, and LangGraph resume."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from pydantic import BaseModel

from codev.agents.schemas import ExecutionPlan, PlannedFileChange, SeedSpec
from codev.config import CodevConfig
from codev.integrations import GitHubClient, JiraClient, parse_slash_command
from codev.intelligence import CodeGraph
from codev.mcp_servers import (
    create_codegraph_mcp_server,
    create_github_mcp_server,
    create_jira_mcp_server,
    create_sandbox_mcp_server,
    run_in_memory_coro,
)
from codev.models import ModelRouter
from codev.security import Citadel, GuardrailViolationError
from codev.state import CodevOrchestrator, CodevPipelineContext


def _sample_adf_doc(paragraph_text: str) -> dict[str, Any]:
    return {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "heading",
                "attrs": {"level": 2},
                "content": [{"type": "text", "text": "Acceptance Criteria"}],
            },
            {
                "type": "paragraph",
                "content": [{"type": "text", "text": paragraph_text}],
            },
        ],
    }


def test_slash_command_parser() -> None:
    cmd1 = parse_slash_command("Hey team\n/factory run PROJ-123\nthanks!")
    assert cmd1 is not None
    assert cmd1.action == "run"
    assert cmd1.ticket_key == "PROJ-123"

    cmd2 = parse_slash_command("/codev revise Please reuse existing validate_token helper")
    assert cmd2 is not None
    assert cmd2.action == "revise"
    assert "validate_token" in cmd2.notes

    cmd3 = parse_slash_command("/factory approve PROJ-123")
    assert cmd3 is not None
    assert cmd3.action == "approve"
    assert cmd3.ticket_key == "PROJ-123"

    cmd4 = parse_slash_command("/factory fix")
    assert cmd4 is not None
    assert cmd4.action == "fix"


@respx.mock
def test_jira_and_github_clients_idempotency_and_adf() -> None:
    jira_base = "https://acme.atlassian.net"
    respx.get(f"{jira_base}/rest/api/3/issue/PROJ-42").mock(
        return_value=httpx.Response(
            200,
            json={
                "fields": {
                    "project": {"key": "PROJ"},
                    "summary": "Clamp negative discount rates in pricing.py",
                    "description": _sample_adf_doc("Negative rates must clamp to 0.0."),
                    "status": {"name": "To Do"},
                    "issuetype": {"name": "Bug"},
                    "labels": ["backend"],
                    "components": [{"name": "pricing"}],
                    "comment": {
                        "comments": [
                            {
                                "id": "10",
                                "author": {"displayName": "PM"},
                                "body": _sample_adf_doc("Confirmed: clamp to 0.0, do not throw."),
                            }
                        ]
                    },
                }
            },
        )
    )
    comment_route = respx.post(f"{jira_base}/rest/api/3/issue/PROJ-42/comment").mock(
        return_value=httpx.Response(201, json={"id": "999"})
    )
    respx.get(f"{jira_base}/rest/api/3/issue/PROJ-42/transitions").mock(
        return_value=httpx.Response(
            200,
            json={"transitions": [{"id": "31", "name": "Start Review", "to": {"name": "In Review"}}]},
        )
    )
    trans_post = respx.post(f"{jira_base}/rest/api/3/issue/PROJ-42/transitions").mock(
        return_value=httpx.Response(204)
    )

    jira = JiraClient(base_url=jira_base, email="bot@acme.com", api_token="tok_placeholder")
    ticket = jira.fetch_ticket("PROJ-42")
    assert ticket.key == "PROJ-42"
    assert "Acceptance Criteria" in ticket.description
    assert len(ticket.comments) == 1
    assert jira.post_comment("PROJ-42", "Opened PR #7") == "999"
    assert comment_route.called
    assert jira.transition_issue("PROJ-42", "In Review") is True
    assert trans_post.called

    # GitHub idempotent PR upsert: 1st call creates, 2nd call updates existing PR
    gh_base = "https://api.github.com"
    open_prs: list[dict[str, Any]] = []

    def list_prs_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=open_prs)

    def create_pr_handler(request: httpx.Request) -> httpx.Response:
        pr_obj = {
            "number": 7,
            "html_url": "https://github.com/acme/billing/pull/7",
            "state": "open",
            "head": {"ref": "feature/PROJ-42-clamp"},
            "base": {"ref": "main"},
        }
        open_prs.append(pr_obj)
        return httpx.Response(201, json=pr_obj)

    patch_pr = respx.patch(f"{gh_base}/repos/acme/billing/pulls/7").mock(
        return_value=httpx.Response(
            200,
            json={
                "number": 7,
                "html_url": "https://github.com/acme/billing/pull/7",
                "state": "open",
            },
        )
    )
    respx.get(f"{gh_base}/repos/acme/billing/pulls").mock(side_effect=list_prs_handler)
    respx.post(f"{gh_base}/repos/acme/billing/pulls").mock(side_effect=create_pr_handler)

    gh = GitHubClient(token="tok_placeholder", api_base_url=gh_base)
    pr1 = gh.upsert_pull_request(
        repo_full_name="acme/billing",
        head_branch="feature/PROJ-42-clamp",
        base_branch="main",
        title="fix(PROJ-42): clamp negative discount",
        body="Initial PR",
    )
    assert pr1.created is True
    assert pr1.number == 7

    pr2 = gh.upsert_pull_request(
        repo_full_name="acme/billing",
        head_branch="feature/PROJ-42-clamp",
        base_branch="main",
        title="fix(PROJ-42): clamp negative discount",
        body="Updated PR on idempotent re-run",
    )
    assert pr2.created is False
    assert pr2.number == 7
    assert patch_pr.called


def test_mcp_servers_tool_registration_and_execution(tmp_path: Path) -> None:
    from mcp.server.mcpserver.exceptions import UnexpectedToolError

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "calc.py").write_text(
        "def add(x: int, y: int) -> int:\n    return x + y\n",
        encoding="utf-8",
    )
    cg = CodeGraph.build(tmp_path)

    cg_mcp = create_codegraph_mcp_server(cg)
    tools = run_in_memory_coro(cg_mcp.list_tools())
    tool_names = {t.name for t in tools}
    assert {"rank_relevant_symbols", "analyze_impact", "get_file_skeleton", "find_reusable_symbols"} <= tool_names

    skel_res = run_in_memory_coro(cg_mcp.call_tool("get_file_skeleton", {"rel_path": "src/calc.py"}))
    assert "def add" in str(skel_res)

    sb_mcp = create_sandbox_mcp_server(tmp_path)
    sb_tools = {t.name for t in run_in_memory_coro(sb_mcp.list_tools())}
    assert {"read_file_span", "patch_file", "create_or_overwrite_file", "run_command"} <= sb_tools

    # Verify Jira & GitHub MCP server factories also register tools cleanly
    jira_mcp = create_jira_mcp_server(JiraClient(base_url="https://x.atlassian.net", api_token="dummy"))
    gh_mcp = create_github_mcp_server(GitHubClient(token="dummy"))
    assert len(run_in_memory_coro(jira_mcp.list_tools())) == 3
    assert len(run_in_memory_coro(gh_mcp.list_tools())) == 3

    # Citadel blocks force-push inside sandbox shell tool
    with pytest.raises((GuardrailViolationError, UnexpectedToolError)):
        run_in_memory_coro(sb_mcp.call_tool("run_command", {"command": "git push origin feature/x --force"}))


@respx.mock
def test_langgraph_affinity_stop_socratic_bailout_and_plan_approval_resume(tmp_path: Path) -> None:
    # Prepare target repository
    repo = tmp_path / "billing_svc"
    (repo / "src").mkdir(parents=True)
    (repo / "specs").mkdir(parents=True)
    (repo / "src" / "pricing.py").write_text(
        "def apply_discount(amount: float, rate: float) -> float:\n    return amount * (1.0 - rate)\n",
        encoding="utf-8",
    )
    (repo / "specs" / "pricing.md").write_text("# Pricing Spec\n", encoding="utf-8")
    (repo / ".codev.yml").write_text(
        """
version: 1
project:
  name: billing-svc
  allowed_jira_projects: ["BILL"]
  sibling_repos: ["ios-mobile-app"]
models:
  provider: mock
workflow:
  require_plan_approval: true
  ambiguity_threshold: 0.30
""",
        encoding="utf-8",
    )

    jira_base = "https://acme.atlassian.net"
    gh_base = "https://api.github.com"

    # Mock endpoints for 3 tickets:
    # 1. MOB-9 (wrong Jira project -> affinity hard stop)
    respx.get(f"{jira_base}/rest/api/3/issue/MOB-9").mock(
        return_value=httpx.Response(
            200,
            json={
                "fields": {
                    "project": {"key": "MOB"},
                    "summary": "Fix SwiftUI tab bar on ios-mobile-app",
                    "description": "Update TabBarView.swift",
                    "status": {"name": "Open"},
                }
            },
        )
    )
    mob_comment = respx.post(f"{jira_base}/rest/api/3/issue/MOB-9/comment").mock(
        return_value=httpx.Response(201, json={"id": "1"})
    )

    # 2. BILL-50 (vague ticket -> Ouroboros Socratic clarification stop)
    respx.get(f"{jira_base}/rest/api/3/issue/BILL-50").mock(
        return_value=httpx.Response(
            200,
            json={
                "fields": {
                    "project": {"key": "BILL"},
                    "summary": "Fix pricing",
                    "description": "Make it better.",
                    "status": {"name": "Open"},
                }
            },
        )
    )
    vague_comment = respx.post(f"{jira_base}/rest/api/3/issue/BILL-50/comment").mock(
        return_value=httpx.Response(201, json={"id": "2"})
    )

    # 3. BILL-101 (clear ticket -> Plan -> Pause -> Unauthorized deny -> Revise -> Approve)
    respx.get(f"{jira_base}/rest/api/3/issue/BILL-101").mock(
        return_value=httpx.Response(
            200,
            json={
                "fields": {
                    "project": {"key": "BILL"},
                    "summary": "Clamp negative discount rate to 0 in apply_discount",
                    "description": "In src/pricing.py, if rate < 0, clamp rate to 0.0 and update specs/pricing.md.",
                    "status": {"name": "To Do"},
                }
            },
        )
    )
    gh_issue_comment = respx.post(f"{gh_base}/repos/acme/billing-svc/issues/12/comments").mock(
        return_value=httpx.Response(201, json={"id": 55})
    )
    respx.get(f"{gh_base}/repos/acme/billing-svc/collaborators/mallory/permission").mock(
        return_value=httpx.Response(200, json={"permission": "read"})
    )

    def mock_llm(role: str, prompt: str, system: str, schema: type[BaseModel] | None) -> Any:
        if schema is SeedSpec:
            if "BILL-50" in prompt:
                return SeedSpec(
                    ticket_key="BILL-50",
                    title="Fix pricing",
                    goal="Unclear pricing adjustment",
                    ambiguity_score=0.85,
                    clarifying_questions=["Which pricing rule in src/pricing.py is incorrect?"],
                )
            return SeedSpec(
                ticket_key="BILL-101",
                title="Clamp negative discount rate to 0",
                goal="Clamp negative rate values to 0.0 in apply_discount.",
                acceptance_criteria=["apply_discount(100, -0.2) returns 100.0"],
                ambiguity_score=0.05,
            )
        if schema is ExecutionPlan:
            extra_doc = ["specs/pricing.md", "README.md"] if "README.md" in prompt and "Human Revision Feedback" in prompt else ["specs/pricing.md"]
            return ExecutionPlan(
                ticket_key="BILL-101",
                branch_name="feature/BILL-101-clamp",
                summary="Extend existing apply_discount in src/pricing.py to clamp negative rates.",
                files_to_change=[
                    PlannedFileChange(
                        path="src/pricing.py",
                        action="modify",
                        rationale="Clamp rate = max(0.0, rate) inside apply_discount.",
                        reused_symbols=["apply_discount"],
                    )
                ],
                spec_files_to_update=extra_doc,
                test_strategy=["Add unit test for negative discount rate."],
                risks=["Minimal; preserves behavior for rate >= 0."],
            )
        raise AssertionError(f"Unexpected schema {schema}")

    cfg = CodevConfig.load(repo)
    citadel = Citadel(guardrails=cfg.guardrails, budgets=cfg.budgets)
    router = ModelRouter(config=cfg.models, mock_handler=mock_llm)
    jira = JiraClient(base_url=jira_base, email="bot@acme.com", api_token="tok_placeholder", citadel=citadel)
    gh = GitHubClient(token="tok_placeholder", api_base_url=gh_base, citadel=citadel)

    ctx = CodevPipelineContext(
        repo_root=repo,
        config=cfg,
        router=router,
        jira=jira,
        github=gh,
        citadel=citadel,
        enable_execution=False,
    )
    orch = CodevOrchestrator(ctx)

    # Case 1: Wrong repo/project key -> hard stop
    res_mismatch = orch.start_run("MOB-9", github_repo="acme/billing-svc")
    assert res_mismatch["status"] == "ABORTED_REPO_MISMATCH"
    assert mob_comment.called

    # Case 2: Vague ticket -> Socratic Jira questions & clean pause
    res_vague = orch.start_run("BILL-50", github_repo="acme/billing-svc")
    assert res_vague["status"] == "WAITING_FOR_CLARIFICATION"
    assert vague_comment.called

    # Case 3: Clear ticket -> generates plan.md & pauses for triggerer ('alice') review
    res_plan = orch.start_run(
        "BILL-101",
        trigger_actor="alice",
        github_repo="acme/billing-svc",
        trigger_issue_number=12,
    )
    assert res_plan["status"] == "WAITING_FOR_PLAN_APPROVAL"
    assert gh_issue_comment.called
    plan_md_path = Path(res_plan["plan_markdown_path"])
    assert plan_md_path.is_file()
    assert "apply_discount" in plan_md_path.read_text(encoding="utf-8")

    # Unauthorized user 'mallory' cannot approve 'alice's run
    res_denied = orch.resume_run("BILL-101", action="approve", actor="mallory")
    assert res_denied["status"] == "ABORTED_UNAUTHORIZED"

    # Authorized 'alice' requests plan revision -> updates plan.md and pauses again
    res_revised = orch.resume_run(
        "BILL-101",
        action="revise",
        actor="alice",
        revision_notes="Also include README.md in spec_files_to_update.",
    )
    assert res_revised["status"] == "WAITING_FOR_PLAN_APPROVAL"
    assert "README.md" in plan_md_path.read_text(encoding="utf-8")

    # Authorized 'alice' approves -> transitions past human gate cleanly!
    res_approved = orch.resume_run("BILL-101", action="approve", actor="alice")
    assert res_approved["status"] == "READY_FOR_EXECUTION"
    assert res_approved["plan_approved"] is True

    # Trusted GitHub Environment approval allows designated lead ('bob') to approve 'alice's plan
    res_plan2 = orch.start_run(
        "BILL-101",
        plan_only=True,
        trigger_actor="alice",
        github_repo="acme/billing-svc",
    )
    assert res_plan2["status"] == "WAITING_FOR_PLAN_APPROVAL"
    res_env_approved = orch.resume_run(
        "BILL-101",
        action="approve",
        actor="bob",
        trusted_env_approval=True,
    )
    assert res_env_approved["status"] == "READY_FOR_EXECUTION"
