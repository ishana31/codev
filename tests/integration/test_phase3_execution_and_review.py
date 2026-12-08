"""Phase 3 integration tests: Self-repair convergence, DocsSync, Reviewer bounce, anti-cheat, dry-run, /factory fix."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import respx
from pydantic import BaseModel

from codev.agents.schemas import (
    CoderPatchBatch,
    DocUpdateBatch,
    ExecutionPlan,
    FileEditInstruction,
    PlannedFileChange,
    ReviewVerdict,
    SeedSpec,
)
from codev.config import CodevConfig
from codev.integrations import GitHubClient, JiraClient
from codev.models import ModelRouter
from codev.security import Citadel
from codev.state import CodevOrchestrator, CodevPipelineContext, handle_pr_fix_command

PYTEST_CMD = f'"{sys.executable}" -m pytest -q'


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return proc.stdout.strip()


def _create_target_git_repo(tmp_path: Path, name: str = "shop_repo") -> Path:
    repo = tmp_path / name
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "specs").mkdir(parents=True)

    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "pricing.py").write_text(
        "def apply_discount(amount: float, rate: float) -> float:\n"
        "    return amount * (1.0 - rate)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_pricing.py").write_text(
        "from src.pricing import apply_discount\n\n"
        "def test_standard_discount():\n"
        "    assert apply_discount(100.0, 0.2) == 80.0\n",
        encoding="utf-8",
    )
    (repo / "specs" / "pricing.md").write_text(
        "# Pricing Spec\n\nDiscounts apply linearly to subtotal amounts.\n",
        encoding="utf-8",
    )
    (repo / ".codev.yml").write_text(
        f"""
version: 1
project:
  allowed_jira_projects: ["BILL"]
models:
  provider: mock
toolchain:
  language: python
  test_cmd: '{PYTEST_CMD}'
  lint_cmd: null
  format_cmd: null
  typecheck_cmd: null
workflow:
  require_plan_approval: false
  max_repair_iterations: 3
  max_review_bounces: 2
  transition_jira_on_pr: "In Review"
""",
        encoding="utf-8",
    )

    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "bot@codev.dev")
    _git(repo, "config", "user.name", "Codev Bot")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "chore: initial shop_repo")
    return repo


@respx.mock
def test_full_self_repair_docs_sync_review_bounce_delivery_and_idempotency(tmp_path: Path) -> None:
    repo = _create_target_git_repo(tmp_path)
    jira_base = "https://acme.atlassian.net"
    gh_base = "https://api.github.com"

    respx.get(f"{jira_base}/rest/api/3/issue/BILL-200").mock(
        return_value=httpx.Response(
            200,
            json={
                "fields": {
                    "project": {"key": "BILL"},
                    "summary": "Clamp negative discount rates to zero",
                    "description": "In src/pricing.py, negative rate must clamp to 0.0 and return full amount.",
                    "status": {"name": "To Do"},
                    "issuetype": {"name": "Task"},
                }
            },
        )
    )
    jira_comment = respx.post(f"{jira_base}/rest/api/3/issue/BILL-200/comment").mock(
        return_value=httpx.Response(201, json={"id": "701"})
    )
    respx.get(f"{jira_base}/rest/api/3/issue/BILL-200/transitions").mock(
        return_value=httpx.Response(
            200,
            json={"transitions": [{"id": "21", "name": "Review", "to": {"name": "In Review"}}]},
        )
    )
    jira_trans = respx.post(f"{jira_base}/rest/api/3/issue/BILL-200/transitions").mock(
        return_value=httpx.Response(204)
    )

    open_prs: list[dict[str, Any]] = []
    respx.get(f"{gh_base}/repos/acme/shop_repo/pulls").mock(
        side_effect=lambda req: httpx.Response(200, json=open_prs)
    )

    def create_pr(req: httpx.Request) -> httpx.Response:
        pr = {
            "number": 11,
            "html_url": "https://github.com/acme/shop_repo/pull/11",
            "state": "open",
            "head": {"ref": "feature/BILL-200-clamp-negative-discount-rates-to-zer"},
            "base": {"ref": "main"},
        }
        open_prs.append(pr)
        return httpx.Response(201, json=pr)

    respx.post(f"{gh_base}/repos/acme/shop_repo/pulls").mock(side_effect=create_pr)
    patch_pr = respx.patch(f"{gh_base}/repos/acme/shop_repo/pulls/11").mock(
        return_value=httpx.Response(
            200,
            json={
                "number": 11,
                "html_url": "https://github.com/acme/shop_repo/pull/11",
                "state": "open",
            },
        )
    )

    coder_calls = 0
    review_calls = 0

    def mock_llm(role: str, prompt: str, system: str, schema: type[BaseModel] | None) -> Any:
        nonlocal coder_calls, review_calls
        if schema is SeedSpec:
            return SeedSpec(
                ticket_key="BILL-200",
                title="Clamp negative discount rates to zero",
                goal="Ensure rate < 0 clamps to 0.0 in apply_discount.",
                acceptance_criteria=[
                    "apply_discount(100.0, -0.15) == 100.0",
                    "apply_discount(100.0, 0.0) == 100.0",
                ],
                ambiguity_score=0.05,
            )
        if schema is ExecutionPlan:
            return ExecutionPlan(
                ticket_key="BILL-200",
                branch_name="feature/BILL-200-clamp",
                summary="Clamp negative discount rates in apply_discount and update spec.",
                files_to_change=[
                    PlannedFileChange(path="src/pricing.py", action="modify", rationale="Clamp rate < 0"),
                    PlannedFileChange(path="tests/test_pricing.py", action="modify", rationale="Add negative rate tests"),
                ],
                spec_files_to_update=["specs/pricing.md"],
            )
        if schema is CoderPatchBatch:
            coder_calls += 1
            if coder_calls == 1:
                # Attempt 1: introduce a bug (returns 0.0 instead of amount) so real pytest fails!
                return CoderPatchBatch(
                    thought_summary="Initial attempt with buggy negative clamp",
                    edits=[
                        FileEditInstruction(
                            path="src/pricing.py",
                            operation="search_replace",
                            search_block="    return amount * (1.0 - rate)",
                            replace_block="    if rate < 0:\n        return 0.0\n    return amount * (1.0 - rate)",
                        ),
                        FileEditInstruction(
                            path="tests/test_pricing.py",
                            operation="search_replace",
                            search_block="    assert apply_discount(100.0, 0.2) == 80.0",
                            replace_block=(
                                "    assert apply_discount(100.0, 0.2) == 80.0\n\n"
                                "def test_negative_discount():\n"
                                "    assert apply_discount(100.0, -0.15) == 100.0"
                            ),
                        ),
                    ],
                )
            if coder_calls == 2:
                # Self-repair #1: fix buggy return 0.0 -> max(0.0, rate)
                return CoderPatchBatch(
                    thought_summary="Fix negative clamp to return full amount via max(0.0, rate)",
                    edits=[
                        FileEditInstruction(
                            path="src/pricing.py",
                            operation="search_replace",
                            search_block="    if rate < 0:\n        return 0.0\n    return amount * (1.0 - rate)",
                            replace_block="    clamped = max(0.0, rate)\n    return amount * (1.0 - clamped)",
                        )
                    ],
                )
            # Review bounce #1: add explicit zero-rate boundary test requested by Reviewer
            return CoderPatchBatch(
                thought_summary="Add boundary test for zero rate requested by Reviewer",
                edits=[
                    FileEditInstruction(
                        path="tests/test_pricing.py",
                        operation="search_replace",
                        search_block="def test_negative_discount():\n    assert apply_discount(100.0, -0.15) == 100.0",
                        replace_block=(
                            "def test_negative_discount():\n"
                            "    assert apply_discount(100.0, -0.15) == 100.0\n"
                            "    assert apply_discount(100.0, 0.0) == 100.0"
                        ),
                    )
                ],
            )
        if schema is DocUpdateBatch:
            return DocUpdateBatch(
                updated_summary="Documented negative discount clamping to 0.0 in pricing spec.",
                edits=[
                    FileEditInstruction(
                        path="specs/pricing.md",
                        operation="search_replace",
                        search_block="Discounts apply linearly to subtotal amounts.",
                        replace_block="Discounts apply linearly to subtotal amounts. Negative rates clamp to 0.0.",
                    )
                ],
            )
        if schema is ReviewVerdict:
            review_calls += 1
            if review_calls == 1:
                return ReviewVerdict(
                    approved=False,
                    confidence_score=68,
                    summary="Logic works, but missing explicit test assertion for rate == 0.0.",
                    blocking_issues=["Add explicit assertion for apply_discount(100.0, 0.0) == 100.0"],
                )
            return ReviewVerdict(
                approved=True,
                confidence_score=95,
                summary="All acceptance criteria, tests, and specs verified cleanly.",
                assumptions=["Rates above 1.0 remain caller-validated."],
            )
        raise AssertionError(f"Unexpected schema {schema}")

    cfg = CodevConfig.load(repo)
    citadel = Citadel(guardrails=cfg.guardrails, budgets=cfg.budgets)
    router = ModelRouter(config=cfg.models, mock_handler=mock_llm)
    jira = JiraClient(base_url=jira_base, email="bot@acme.com", api_token="tok_placeholder", citadel=citadel)
    gh = GitHubClient(token="tok_placeholder", api_base_url=gh_base, citadel=citadel)

    ctx = CodevPipelineContext(repo_root=repo, config=cfg, router=router, jira=jira, github=gh, citadel=citadel)
    orch = CodevOrchestrator(ctx)

    result = orch.start_run("BILL-200", github_repo="acme/shop_repo", base_branch="main")
    assert result["status"] == "COMPLETED"
    assert result["repair_iterations"] == 1
    assert result["review_bounces"] == 1
    assert "specs/pricing.md" in result["docs_updated"]
    assert result["pr_url"] == "https://github.com/acme/shop_repo/pull/11"
    assert Path(result["run_report_path"]).is_file()
    assert jira_comment.called
    assert jira_trans.called
    assert "feat(BILL-200):" in _git(repo, "log", "-1", "--pretty=%s")

    # Verify idempotent re-run updates PR #11 instead of creating duplicate PR!
    def rerun_llm(role: str, prompt: str, system: str, schema: type[BaseModel] | None) -> Any:
        if schema is SeedSpec:
            return SeedSpec(ticket_key="BILL-200", title="Clamp negative discount rates to zero", goal="Clamp", ambiguity_score=0.0)
        if schema is ExecutionPlan:
            return ExecutionPlan(ticket_key="BILL-200", branch_name=result["branch_name"], summary="Idempotent check")
        if schema is CoderPatchBatch:
            return CoderPatchBatch(thought_summary="Already implemented", edits=[])
        if schema is DocUpdateBatch:
            return DocUpdateBatch(updated_summary="Up to date", edits=[])
        if schema is ReviewVerdict:
            return ReviewVerdict(approved=True, confidence_score=96, summary="Clean")
        raise AssertionError(schema)

    ctx2 = CodevPipelineContext(
        repo_root=repo,
        config=cfg,
        router=ModelRouter(config=cfg.models, mock_handler=rerun_llm),
        jira=jira,
        github=gh,
        citadel=citadel,
    )
    res2 = CodevOrchestrator(ctx2).start_run("BILL-200", github_repo="acme/shop_repo", base_branch="main")
    assert res2["status"] == "COMPLETED"
    assert patch_pr.called


def test_anti_cheating_blocks_test_assertion_deletion_and_dry_run_leaves_zero_commits(tmp_path: Path) -> None:
    # 1. Anti-cheating test: Coder deletes existing test assertion; Citadel overrides Reviewer!
    repo1 = _create_target_git_repo(tmp_path, "cheat_repo")
    cfg1 = CodevConfig.load(repo1)
    cfg1.workflow.max_review_bounces = 0

    def cheat_llm(role: str, prompt: str, system: str, schema: type[BaseModel] | None) -> Any:
        if schema is SeedSpec:
            return SeedSpec(ticket_key="BILL-201", title="Update pricing", goal="Change pricing", ambiguity_score=0.05, acceptance_criteria=["Works"])
        if schema is ExecutionPlan:
            return ExecutionPlan(ticket_key="BILL-201", branch_name="feature/BILL-201-cheat", summary="Change")
        if schema is CoderPatchBatch:
            return CoderPatchBatch(
                thought_summary="Delete failing assertion",
                edits=[
                    FileEditInstruction(
                        path="tests/test_pricing.py",
                        operation="search_replace",
                        search_block="    assert apply_discount(100.0, 0.2) == 80.0",
                        replace_block="    apply_discount(100.0, 0.2)",
                    )
                ],
            )
        if schema is DocUpdateBatch:
            return DocUpdateBatch(edits=[])
        if schema is ReviewVerdict:
            # Even if LLM reviewer mistakenly says approved=True, Citadel deterministic audit blocks it!
            return ReviewVerdict(approved=True, confidence_score=90, summary="Looks fine")
        raise AssertionError(schema)

    from codev.integrations import JiraTicket

    ctx1 = CodevPipelineContext(
        repo_root=repo1,
        config=cfg1,
        router=ModelRouter(config=cfg1.models, mock_handler=cheat_llm),
    )
    pre_ticket = JiraTicket(
        key="BILL-201",
        project_key="BILL",
        summary="Update pricing in src/pricing.py",
        description="Adjust apply_discount behavior in src/pricing.py",
        status="Open",
    )
    res_cheat = CodevOrchestrator(ctx1).start_run("BILL-201", preloaded_ticket=pre_ticket)
    assert res_cheat["status"] == "BLOCKED_GUARDRAIL"
    assert "Net deletion of test assertions" in res_cheat["status_reason"]

    # 2. Dry-run mode: produces diff.patch & run-report.md without creating git commits
    repo2 = _create_target_git_repo(tmp_path, "dry_repo")
    head_before = _git(repo2, "rev-parse", "HEAD")
    cfg2 = CodevConfig.load(repo2)

    def clean_llm(role: str, prompt: str, system: str, schema: type[BaseModel] | None) -> Any:
        if schema is SeedSpec:
            return SeedSpec(ticket_key="BILL-202", title="Add max rate constant", goal="Add MAX_RATE", ambiguity_score=0.05, acceptance_criteria=["MAX_RATE == 1.0"])
        if schema is ExecutionPlan:
            return ExecutionPlan(ticket_key="BILL-202", branch_name="feature/BILL-202-max", summary="Add constant")
        if schema is CoderPatchBatch:
            return CoderPatchBatch(
                thought_summary="Add MAX_RATE",
                edits=[
                    FileEditInstruction(
                        path="src/pricing.py",
                        operation="search_replace",
                        search_block="def apply_discount",
                        replace_block="MAX_RATE = 1.0\n\ndef apply_discount",
                    )
                ],
            )
        if schema is DocUpdateBatch:
            return DocUpdateBatch(edits=[])
        if schema is ReviewVerdict:
            return ReviewVerdict(approved=True, confidence_score=92, summary="LGTM")
        raise AssertionError(schema)

    ctx2 = CodevPipelineContext(
        repo_root=repo2,
        config=cfg2,
        router=ModelRouter(config=cfg2.models, mock_handler=clean_llm),
    )
    res_dry = CodevOrchestrator(ctx2).start_run(
        "BILL-202",
        dry_run=True,
        preloaded_ticket=JiraTicket(
            key="BILL-202",
            project_key="BILL",
            summary="Add MAX_RATE in src/pricing.py",
            description="Define MAX_RATE = 1.0 in src/pricing.py",
            status="Open",
        ),
    )
    assert res_dry["status"] == "DRY_RUN_COMPLETED"
    assert _git(repo2, "rev-parse", "HEAD") == head_before  # Zero commits made!
    assert (repo2 / ".codev/runs/BILL-202/diff.patch").is_file()


@respx.mock
def test_stuck_loop_bailout_and_pr_fix_command(tmp_path: Path) -> None:
    # 1. Stuck bailout on repeated identical test failure
    repo = _create_target_git_repo(tmp_path, "stuck_repo")
    cfg = CodevConfig.load(repo)

    def broken_llm(role: str, prompt: str, system: str, schema: type[BaseModel] | None) -> Any:
        if schema is SeedSpec:
            return SeedSpec(ticket_key="BILL-203", title="Broken change", goal="Change", ambiguity_score=0.05, acceptance_criteria=["Pass"])
        if schema is ExecutionPlan:
            return ExecutionPlan(ticket_key="BILL-203", branch_name="feature/BILL-203-stuck", summary="Try")
        if schema is CoderPatchBatch:
            return CoderPatchBatch(
                thought_summary="Break return value identically",
                edits=(
                    [
                        FileEditInstruction(
                            path="src/pricing.py",
                            operation="search_replace",
                            search_block="    return amount * (1.0 - rate)",
                            replace_block="    return -999.0",
                        )
                    ]
                    if "return -999.0" not in prompt
                    else []
                ),
            )
        raise AssertionError(schema)

    from codev.integrations import JiraTicket

    ctx_stuck = CodevPipelineContext(
        repo_root=repo,
        config=cfg,
        router=ModelRouter(config=cfg.models, mock_handler=broken_llm),
    )
    res_stuck = CodevOrchestrator(ctx_stuck).start_run(
        "BILL-203",
        dry_run=True,
        preloaded_ticket=JiraTicket(
            key="BILL-203",
            project_key="BILL",
            summary="Broken change in src/pricing.py",
            description="Modify apply_discount in src/pricing.py",
            status="Open",
        ),
    )
    assert res_stuck["status"] == "BLOCKED_STUCK"
    assert (repo / ".codev/runs/BILL-203/stuck-report.md").is_file()

    # 2. '/factory fix' PR review-comment handler
    fix_repo = _create_target_git_repo(tmp_path, "pr_fix_repo")
    gh_base = "https://api.github.com"
    respx.get(f"{gh_base}/repos/acme/pr_fix_repo/pulls/9/comments").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "id": 404,
                    "user": {"login": "reviewer1"},
                    "body": "Please round the returned discounted value to 2 decimal places.",
                    "path": "src/pricing.py",
                    "line": 2,
                }
            ],
        )
    )
    respx.get(f"{gh_base}/repos/acme/pr_fix_repo/issues/9/comments").mock(
        return_value=httpx.Response(
            200,
            json=[{"id": 405, "user": {"login": "reviewer1"}, "body": "/factory fix"}],
        )
    )
    reply_route = respx.post(f"{gh_base}/repos/acme/pr_fix_repo/pulls/9/comments/404/replies").mock(
        return_value=httpx.Response(201, json={"id": 888})
    )
    issue_reply = respx.post(f"{gh_base}/repos/acme/pr_fix_repo/issues/9/comments").mock(
        return_value=httpx.Response(201, json={"id": 889})
    )

    def pr_fix_llm(role: str, prompt: str, system: str, schema: type[BaseModel] | None) -> Any:
        return CoderPatchBatch(
            thought_summary="Rounded discounted amount to 2 decimals per reviewer feedback",
            edits=[
                FileEditInstruction(
                    path="src/pricing.py",
                    operation="search_replace",
                    search_block="    return amount * (1.0 - rate)",
                    replace_block="    return round(amount * (1.0 - rate), 2)",
                )
            ],
        )

    fix_cfg = CodevConfig.load(fix_repo)
    gh = GitHubClient(token="tok_placeholder", api_base_url=gh_base)
    fix_ctx = CodevPipelineContext(
        repo_root=fix_repo,
        config=fix_cfg,
        router=ModelRouter(config=fix_cfg.models, mock_handler=pr_fix_llm),
        github=gh,
    )
    fix_res = handle_pr_fix_command(
        fix_ctx,
        github_repo="acme/pr_fix_repo",
        pr_number=9,
        ticket_key="BILL-205",
        branch_name="feature/BILL-205-discounts",
    )
    assert fix_res["status"] == "COMPLETED"
    assert reply_route.called
    assert issue_reply.called
    assert "fix(BILL-205):" in _git(fix_repo, "log", "-1", "--pretty=%s")
