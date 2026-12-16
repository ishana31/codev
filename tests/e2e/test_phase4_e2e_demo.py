"""Phase 4 End-to-End Demo, CLI, Config Schema, and GitHub Actions Workflow Verification."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import respx
import yaml
from pydantic import BaseModel
from typer.testing import CliRunner

from codev.agents.schemas import (
    CoderPatchBatch,
    DocUpdateBatch,
    ExecutionPlan,
    FileEditInstruction,
    PlannedFileChange,
    ReviewVerdict,
    SeedSpec,
)
from codev.cli import app
from codev.config import CodevConfig
from codev.integrations import GitHubClient, JiraClient
from codev.models import ModelRouter
from codev.security import Citadel
from codev.state import CodevOrchestrator, CodevPipelineContext

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_REPO_SRC = REPO_ROOT / "examples" / "sample-repo"
PYTEST_CMD = f'"{sys.executable}" -m pytest -q'


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return proc.stdout.strip()


def test_example_config_and_github_workflows_are_valid() -> None:
    # 1. Validate .codev.example.yml loads strictly into CodevConfig
    example_raw = yaml.safe_load((REPO_ROOT / ".codev.example.yml").read_text(encoding="utf-8"))
    cfg = CodevConfig.model_validate(example_raw)
    assert cfg.version == 1
    assert cfg.guardrails.allow_new_dependencies is False

    # 2. Validate reusable, caller, and CI GitHub Actions workflows
    reusable_wf = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/codev-reusable.yml").read_text(encoding="utf-8")
    )
    on_key = reusable_wf.get("on") or reusable_wf.get(True)
    assert "workflow_call" in on_key
    assert "concurrency" in reusable_wf
    assert reusable_wf["permissions"]["pull-requests"] == "write"
    assert {"codev-plan", "codev-execute", "codev-followup"} <= set(reusable_wf["jobs"].keys())
    assert reusable_wf["jobs"]["codev-execute"]["needs"] == "codev-plan"
    assert "environment" in reusable_wf["jobs"]["codev-execute"]

    caller_wf = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/codev-caller.example.yml").read_text(encoding="utf-8")
    )
    caller_on = caller_wf.get("on") or caller_wf.get(True)
    assert {"workflow_dispatch", "issue_comment", "issues"} <= set(caller_on.keys())

    ci_wf = yaml.safe_load((REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    assert "lint-typecheck-test" in ci_wf["jobs"]


def test_cli_doctor_graph_and_schema_commands(tmp_path: Path) -> None:
    runner = CliRunner()

    res_doc = runner.invoke(app, ["doctor", "-C", str(SAMPLE_REPO_SRC)])
    assert res_doc.exit_code == 0
    assert "Tree-sitter" in res_doc.stdout

    res_graph = runner.invoke(app, ["graph", "-C", str(SAMPLE_REPO_SRC), "--json"])
    assert res_graph.exit_code == 0
    stats = json.loads(res_graph.stdout)
    assert stats["symbols_indexed"] >= 2

    res_skel = runner.invoke(
        app,
        ["graph", "-C", str(SAMPLE_REPO_SRC), "--skeleton", "src/taskflow/quotas.py"],
    )
    assert res_skel.exit_code == 0
    assert "def is_within_quota" in res_skel.stdout

    schema_out = tmp_path / "codev.schema.json"
    res_schema = runner.invoke(app, ["schema", "--output", str(schema_out)])
    assert res_schema.exit_code == 0
    assert schema_out.is_file()
    parsed_schema = json.loads(schema_out.read_text(encoding="utf-8"))
    assert "properties" in parsed_schema


@respx.mock
def test_end_to_end_sample_repo_jira_to_reviewed_pr(tmp_path: Path) -> None:
    """Full E2E run against examples/sample-repo:
    Jira intake -> Affinity Guard -> CodeGraph (with git co-change) -> Ouroboros SeedSpec ->
    Ponytail Plan -> Pause for Human Approval -> Resume Approve -> Branch & Code ->
    Real pytest execution -> Spec .md update -> Fresh Reviewer + Citadel Audit -> PR + Jira Transition!
    """
    target_repo = tmp_path / "taskflow"
    shutil.copytree(SAMPLE_REPO_SRC, target_repo)

    # Configure sample repo test command to use current venv Python inside sandbox
    cfg_path = target_repo / ".codev.yml"
    cfg_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg_data["models"] = {"provider": "mock"}
    cfg_data["toolchain"] = {
        "language": "python",
        "test_cmd": PYTEST_CMD,
        "lint_cmd": None,
        "format_cmd": None,
        "typecheck_cmd": None,
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    # Initialize git repo with co-change history linking quotas.py <-> specs/quota-policy.md
    _git(target_repo, "init", "-b", "main")
    _git(target_repo, "config", "user.email", "dev@taskflow.io")
    _git(target_repo, "config", "user.name", "TaskFlow Dev")
    _git(target_repo, "add", ".")
    _git(target_repo, "commit", "-m", "feat: initial taskflow quota service")

    # Add a co-change commit so Git Co-Change graph links src/taskflow/quotas.py and specs/quota-policy.md
    spec_file = target_repo / "specs" / "quota-policy.md"
    spec_file.write_text(
        spec_file.read_text(encoding="utf-8") + "- Zero usage is always within non-negative limits.\n",
        encoding="utf-8",
    )
    quotas_file = target_repo / "src" / "taskflow" / "quotas.py"
    quotas_file.write_text(
        quotas_file.read_text(encoding="utf-8").replace(
            '"""Quota enforcement module for TaskFlow sample service."""',
            '"""Quota enforcement module for TaskFlow sample service (v1)."""',
        ),
        encoding="utf-8",
    )
    _git(target_repo, "add", "src/taskflow/quotas.py", "specs/quota-policy.md")
    _git(target_repo, "commit", "-m", "docs: clarify zero usage quota rule")

    # Verify baseline tests pass on sample-repo before agent runs
    baseline = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=target_repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert baseline.returncode == 0

    # Mock Jira & GitHub endpoints for ticket FLOW-301
    jira_base = "https://taskflow.atlassian.net"
    gh_base = "https://api.github.com"

    respx.get(f"{jira_base}/rest/api/3/issue/FLOW-301").mock(
        return_value=httpx.Response(
            200,
            json={
                "fields": {
                    "project": {"key": "FLOW"},
                    "summary": "Add optional burst_allowance to is_within_quota",
                    "description": (
                        "Extend `is_within_quota(current_usage, plan_limit, burst_allowance=0)` in "
                        "`src/taskflow/quotas.py` and `TaskSubmissionService.can_submit_task` so "
                        "accounts can burst up to `plan_limit + burst_allowance`. Reject negative "
                        "`burst_allowance` with `ValueError`. Update `specs/quota-policy.md`."
                    ),
                    "status": {"name": "Selected for Development"},
                    "issuetype": {"name": "Story"},
                    "labels": ["quota", "taskflow"],
                }
            },
        )
    )
    jira_comment = respx.post(f"{jira_base}/rest/api/3/issue/FLOW-301/comment").mock(
        return_value=httpx.Response(201, json={"id": "501"})
    )
    respx.get(f"{jira_base}/rest/api/3/issue/FLOW-301/transitions").mock(
        return_value=httpx.Response(
            200,
            json={"transitions": [{"id": "41", "name": "Submit for Review", "to": {"name": "In Review"}}]},
        )
    )
    jira_transition = respx.post(f"{jira_base}/rest/api/3/issue/FLOW-301/transitions").mock(
        return_value=httpx.Response(204)
    )

    gh_plan_comment = respx.post(f"{gh_base}/repos/acme/taskflow/issues/5/comments").mock(
        return_value=httpx.Response(201, json={"id": 901})
    )
    respx.get(f"{gh_base}/repos/acme/taskflow/pulls").mock(
        return_value=httpx.Response(200, json=[])
    )
    gh_create_pr = respx.post(f"{gh_base}/repos/acme/taskflow/pulls").mock(
        return_value=httpx.Response(
            201,
            json={
                "number": 21,
                "html_url": "https://github.com/acme/taskflow/pull/21",
                "state": "open",
                "head": {"ref": "feature/FLOW-301-add-optional-burst-allowance-to-is-w"},
                "base": {"ref": "main"},
            },
        )
    )

    def e2e_llm(role: str, prompt: str, system: str, schema: type[BaseModel] | None) -> Any:
        if schema is SeedSpec:
            return SeedSpec(
                ticket_key="FLOW-301",
                title="Add optional burst_allowance to is_within_quota",
                goal="Allow burst_allowance >= 0 on is_within_quota and TaskSubmissionService.can_submit_task.",
                acceptance_criteria=[
                    "is_within_quota(12, 10, burst_allowance=2) returns True",
                    "is_within_quota(13, 10, burst_allowance=2) returns False",
                    "Negative burst_allowance raises ValueError",
                    "specs/quota-policy.md documents burst_allowance",
                ],
                ambiguity_score=0.05,
            )
        if schema is ExecutionPlan:
            # Verify CodeGraph surfaced service.py caller AND co-changed specs/quota-policy.md in prompt!
            assert "service.py" in prompt
            assert "specs/quota-policy.md" in prompt
            return ExecutionPlan(
                ticket_key="FLOW-301",
                branch_name="feature/FLOW-301-burst-allowance",
                summary="Extend existing is_within_quota and can_submit_task with optional burst_allowance=0.",
                files_to_change=[
                    PlannedFileChange(
                        path="src/taskflow/quotas.py",
                        action="modify",
                        rationale="Add burst_allowance: int = 0 parameter and negative validation.",
                        reused_symbols=["is_within_quota"],
                    ),
                    PlannedFileChange(
                        path="src/taskflow/service.py",
                        action="modify",
                        rationale="Forward burst_allowance: int = 0 in can_submit_task.",
                        reused_symbols=["TaskSubmissionService.can_submit_task"],
                    ),
                    PlannedFileChange(
                        path="tests/test_quotas.py",
                        action="modify",
                        rationale="Add unit tests for burst allowance and negative burst_allowance error.",
                    ),
                ],
                spec_files_to_update=["specs/quota-policy.md"],
                test_strategy=["Run pytest verifying default backwards compatibility, burst cap, and ValueError."],
                risks=["Default burst_allowance=0 preserves 100% backwards compatibility."],
            )
        if schema is CoderPatchBatch:
            return CoderPatchBatch(
                thought_summary="Added burst_allowance=0 to quotas.py, service.py, and tests/test_quotas.py.",
                edits=[
                    FileEditInstruction(
                        path="src/taskflow/quotas.py",
                        operation="search_replace",
                        search_block=(
                            "def is_within_quota(current_usage: int, plan_limit: int) -> bool:\n"
                            '    """Return True when current_usage does not exceed plan_limit."""\n'
                            "    if plan_limit < 0:\n"
                            '        raise ValueError("plan_limit must be non-negative")\n'
                            "    return current_usage <= plan_limit"
                        ),
                        replace_block=(
                            "def is_within_quota(\n"
                            "    current_usage: int,\n"
                            "    plan_limit: int,\n"
                            "    burst_allowance: int = 0,\n"
                            ") -> bool:\n"
                            '    """Return True when current_usage does not exceed plan_limit + burst_allowance."""\n'
                            "    if plan_limit < 0:\n"
                            '        raise ValueError("plan_limit must be non-negative")\n'
                            "    if burst_allowance < 0:\n"
                            '        raise ValueError("burst_allowance must be non-negative")\n'
                            "    return current_usage <= (plan_limit + burst_allowance)"
                        ),
                    ),
                    FileEditInstruction(
                        path="src/taskflow/service.py",
                        operation="search_replace",
                        search_block=(
                            "    def can_submit_task(self, used: int, limit: int) -> bool:\n"
                            "        return is_within_quota(used, limit)"
                        ),
                        replace_block=(
                            "    def can_submit_task(\n"
                            "        self,\n"
                            "        used: int,\n"
                            "        limit: int,\n"
                            "        burst_allowance: int = 0,\n"
                            "    ) -> bool:\n"
                            "        return is_within_quota(used, limit, burst_allowance=burst_allowance)"
                        ),
                    ),
                    FileEditInstruction(
                        path="tests/test_quotas.py",
                        operation="search_replace",
                        search_block=(
                            "def test_negative_limit_raises() -> None:\n"
                            "    with pytest.raises(ValueError):\n"
                            "        is_within_quota(0, -1)"
                        ),
                        replace_block=(
                            "def test_negative_limit_raises() -> None:\n"
                            "    with pytest.raises(ValueError):\n"
                            "        is_within_quota(0, -1)\n\n\n"
                            "def test_burst_allowance_and_validation() -> None:\n"
                            "    svc = TaskSubmissionService()\n"
                            "    assert svc.can_submit_task(12, 10, burst_allowance=2) is True\n"
                            "    assert svc.can_submit_task(13, 10, burst_allowance=2) is False\n"
                            "    with pytest.raises(ValueError):\n"
                            "        is_within_quota(5, 10, burst_allowance=-1)"
                        ),
                    ),
                ],
            )
        if schema is DocUpdateBatch:
            return DocUpdateBatch(
                updated_summary="Documented optional burst_allowance parameter and validation rule in quota-policy.md.",
                edits=[
                    FileEditInstruction(
                        path="specs/quota-policy.md",
                        operation="search_replace",
                        search_block="- Requests are permitted when `current_usage <= plan_limit`.\n- Negative `plan_limit` values raise `ValueError`.",
                        replace_block=(
                            "- Requests are permitted when `current_usage <= plan_limit + burst_allowance` "
                            "(default `burst_allowance = 0`).\n"
                            "- Negative `plan_limit` or `burst_allowance` values raise `ValueError`."
                        ),
                    )
                ],
            )
        if schema is ReviewVerdict:
            return ReviewVerdict(
                approved=True,
                confidence_score=96,
                summary="Minimal backwards-compatible implementation; tests and quota-policy.md spec verified.",
                assumptions=["burst_allowance uses integer units matching plan_limit."],
            )
        raise AssertionError(f"Unhandled schema {schema}")

    cfg = CodevConfig.load(target_repo)
    citadel = Citadel(guardrails=cfg.guardrails, budgets=cfg.budgets)
    jira = JiraClient(base_url=jira_base, email="bot@taskflow.io", api_token="tok_placeholder", citadel=citadel)
    gh = GitHubClient(token="tok_placeholder", api_base_url=gh_base, citadel=citadel)

    ctx = CodevPipelineContext(
        repo_root=target_repo,
        config=cfg,
        router=ModelRouter(config=cfg.models, mock_handler=e2e_llm),
        jira=jira,
        github=gh,
        citadel=citadel,
    )
    orch = CodevOrchestrator(ctx)

    # Phase A: Trigger run -> writes plan.md, posts GitHub review comment, pauses for human approval!
    paused = orch.start_run(
        "FLOW-301",
        trigger_actor="techlead",
        github_repo="acme/taskflow",
        trigger_issue_number=5,
        base_branch="main",
    )
    assert paused["status"] == "WAITING_FOR_PLAN_APPROVAL"
    assert gh_plan_comment.called
    assert (target_repo / ".codev/runs/FLOW-301/plan.md").is_file()

    # Phase B: Human requester '@techlead' approves -> resumes from saved checkpoint & delivers PR!
    ctx_resume = CodevPipelineContext(
        repo_root=target_repo,
        config=cfg,
        router=ModelRouter(config=cfg.models, mock_handler=e2e_llm),
        jira=jira,
        github=gh,
        citadel=citadel,
    )
    completed = CodevOrchestrator(ctx_resume).resume_run(
        "FLOW-301",
        action="approve",
        actor="techlead",
    )
    assert completed["status"] == "COMPLETED"
    assert completed["test_passed"] is True
    assert completed["repair_iterations"] == 0
    assert completed["pr_url"] == "https://github.com/acme/taskflow/pull/21"
    assert "specs/quota-policy.md" in completed["docs_updated"]
    assert gh_create_pr.called
    assert jira_comment.called
    assert jira_transition.called

    # Verify branch, Conventional Commit, PR body, and Run Report artifacts
    active_branch = _git(target_repo, "rev-parse", "--abbrev-ref", "HEAD")
    assert active_branch.startswith("feature/FLOW-301-")
    last_commit = _git(target_repo, "log", "-1", "--pretty=%s")
    assert last_commit.startswith("feat(FLOW-301):")

    pr_body_md = (target_repo / ".codev/runs/FLOW-301/pr-body.md").read_text(encoding="utf-8")
    assert "96/100" in pr_body_md
    assert "specs/quota-policy.md" in pr_body_md

    report_json = json.loads(
        (target_repo / ".codev/runs/FLOW-301/run-report.json").read_text(encoding="utf-8")
    )
    assert report_json["status"] == "COMPLETED"
    assert report_json["telemetry"]["totals"]["model_calls"] >= 4
