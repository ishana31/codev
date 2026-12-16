"""Codev Local & CI CLI: run, resume, fix-pr, handle-comment, graph, doctor, schema, and mcp."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from codev.config import CodevConfig, detect_toolchain
from codev.integrations import (
    GitHubClient,
    GitHubError,
    JiraClient,
    JiraError,
    JiraTicket,
    parse_slash_command,
)
from codev.integrations.jira import normalize_jira_base_url
from codev.intelligence import CodeGraph
from codev.intelligence.parsers import get_ts_language
from codev.mcp_servers import (
    create_codegraph_mcp_server,
    create_github_mcp_server,
    create_jira_mcp_server,
    create_sandbox_mcp_server,
)
from codev.models import ModelInvocationError
from codev.security import Citadel
from codev.state import CodevOrchestrator, CodevPipelineContext, handle_pr_fix_command

load_dotenv()

app = typer.Typer(
    name="codev",
    help="Codev: Autonomous Jira-to-Reviewed-PR Engineering Agent.",
    no_args_is_help=True,
)
console = Console()


def _build_context(repo_root: Path, cfg: CodevConfig) -> CodevPipelineContext:
    citadel = Citadel(guardrails=cfg.guardrails, budgets=cfg.budgets)
    jira = (
        JiraClient(citadel=citadel)
        if os.environ.get("JIRA_BASE_URL") and os.environ.get("JIRA_API_TOKEN")
        else None
    )
    github = GitHubClient(citadel=citadel) if os.environ.get("GITHUB_TOKEN") else None
    return CodevPipelineContext(
        repo_root=repo_root,
        config=cfg,
        jira=jira,
        github=github,
        citadel=citadel,
    )


def _load_offline_ticket(ticket_json_path: Path) -> JiraTicket:
    raw = json.loads(ticket_json_path.read_text(encoding="utf-8"))
    key = str(raw["key"]).upper()
    return JiraTicket(
        key=key,
        project_key=str(raw.get("project_key") or key.split("-")[0]).upper(),
        summary=str(raw["summary"]),
        description=str(raw.get("description", "")),
        status=str(raw.get("status", "Open")),
        issue_type=str(raw.get("issue_type", "Task")),
        labels=list(raw.get("labels", [])),
        components=list(raw.get("components", [])),
        url=str(raw.get("url", "")),
    )


def _print_state_summary(state: dict[str, object]) -> None:
    status = str(state.get("status", "UNKNOWN"))
    color = (
        "green"
        if status in {"COMPLETED", "DRY_RUN_COMPLETED", "READY_FOR_EXECUTION"}
        else ("yellow" if status.startswith("WAITING_") else "red")
    )
    lines = [
        f"[bold]Ticket:[/bold] {state.get('ticket_key', '')}",
        f"[bold]Status:[/bold] [{color}]{status}[/{color}]",
        f"[bold]Detail:[/bold] {state.get('status_reason', '')}",
    ]
    if state.get("branch_name"):
        lines.append(f"[bold]Branch:[/bold] {state['branch_name']}")
    if state.get("plan_markdown_path"):
        lines.append(f"[bold]Plan Artifact:[/bold] {state['plan_markdown_path']}")
    if state.get("pr_url"):
        lines.append(f"[bold]Pull Request:[/bold] {state['pr_url']}")
    if state.get("run_report_path"):
        lines.append(f"[bold]Run Report:[/bold] {state['run_report_path']}")
    console.print(Panel("\n".join(lines), title="Codev Run Summary", expand=False))


def _write_github_outputs(state: dict[str, object]) -> None:
    """Emit step outputs to GITHUB_OUTPUT when running inside GitHub Actions."""
    gh_out = os.environ.get("GITHUB_OUTPUT", "").strip()
    if not gh_out:
        return
    status = str(state.get("status", ""))
    plan_ready = "true" if status == "WAITING_FOR_PLAN_APPROVAL" else "false"
    kv = {
        "ticket_key": str(state.get("ticket_key", "")),
        "status": status,
        "plan_ready": plan_ready,
        "branch_name": str(state.get("branch_name", "")),
        "pr_url": str(state.get("pr_url", "")),
    }
    out_path = Path(gh_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        for k, v in kv.items():
            clean_v = v.replace("\r", " ").replace("\n", " ")
            fh.write(f"{k}={clean_v}\n")


@app.command("run")
def cmd_run(
    ticket_key: Annotated[str, typer.Argument(help="Jira ticket key, e.g. PROJ-123")],
    repo_root: Annotated[Path, typer.Option("--repo-root", "-C", help="Target repository root")] = Path("."),
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Generate plan and diff without pushing")] = False,
    auto_approve: Annotated[bool, typer.Option("--auto-approve", help="Bypass interactive plan pause")] = False,
    plan_only: Annotated[bool, typer.Option("--plan-only", help="Run intake, CodeGraph, and Planner only, then pause")] = False,
    post_plan_to_jira: Annotated[bool, typer.Option("--post-plan-to-jira", help="Post generated plan onto Jira ticket")] = False,
    actor: Annotated[str, typer.Option("--actor", help="GitHub username triggering the run")] = "",
    github_repo: Annotated[str, typer.Option("--github-repo", help="owner/repo slug")] = "",
    issue_number: Annotated[int | None, typer.Option("--issue-number", help="Triggering issue/PR number")] = None,
    base_branch: Annotated[str, typer.Option("--base-branch", help="Target base branch for PR")] = "main",
    ticket_json: Annotated[Path | None, typer.Option("--ticket-json", help="Offline Jira ticket JSON file")] = None,
) -> None:
    """Start a Jira-to-PR Codev run (pausing at plan review unless --auto-approve or configured)."""
    root = repo_root.resolve()
    cfg = CodevConfig.load(root)
    ctx = _build_context(root, cfg)
    orch = CodevOrchestrator(ctx)

    preloaded = _load_offline_ticket(ticket_json) if ticket_json else None
    gh_slug = github_repo or os.environ.get("GITHUB_REPOSITORY", "")
    trig_actor = actor or os.environ.get("GITHUB_ACTOR", "")

    try:
        state = orch.start_run(
            ticket_key,
            dry_run=dry_run,
            auto_approve_plan=auto_approve,
            plan_only=plan_only,
            post_plan_to_jira=post_plan_to_jira,
            trigger_actor=trig_actor,
            github_repo=gh_slug,
            trigger_issue_number=issue_number,
            base_branch=base_branch,
            preloaded_ticket=preloaded,
        )
    except (JiraError, GitHubError, ModelInvocationError) as exc:
        console.print(Panel(str(exc), title="[red]Codev Integration Error[/red]", expand=False))
        raise typer.Exit(code=1) from None
    state_dict = dict(state)
    _write_github_outputs(state_dict)
    _print_state_summary(state_dict)
    if str(state.get("status", "")).startswith(("ABORTED_", "BLOCKED_")):
        raise typer.Exit(code=1)


@app.command("resume")
def cmd_resume(
    ticket_key: Annotated[str, typer.Argument(help="Jira ticket key to resume, e.g. PROJ-123")],
    action: Annotated[Literal["approve", "revise", "retry"], typer.Option("--action", "-a")] = "approve",
    notes: Annotated[str, typer.Option("--notes", "-n", help="Revision notes for --action revise")] = "",
    actor: Annotated[str, typer.Option("--actor", help="GitHub username approving/revising")] = "",
    trusted_env_approval: Annotated[bool, typer.Option("--trusted-env-approval", help="Trust GitHub Environment reviewer authorization")] = False,
    repo_root: Annotated[Path, typer.Option("--repo-root", "-C")] = Path("."),
) -> None:
    """Resume a checkpointed Codev run (approve plan, revise plan, or retry from last good stage)."""
    root = repo_root.resolve()
    cfg = CodevConfig.load(root)
    ctx = _build_context(root, cfg)
    orch = CodevOrchestrator(ctx)
    trig_actor = actor or os.environ.get("GITHUB_ACTOR", "")

    try:
        state = orch.resume_run(
            ticket_key,
            action=action,
            actor=trig_actor,
            revision_notes=notes,
            trusted_env_approval=trusted_env_approval,
        )
    except (JiraError, GitHubError, ModelInvocationError, RuntimeError) as exc:
        console.print(Panel(str(exc), title="[red]Codev Resume Error[/red]", expand=False))
        raise typer.Exit(code=1) from None
    state_dict = dict(state)
    _write_github_outputs(state_dict)
    _print_state_summary(state_dict)
    if str(state.get("status", "")).startswith(("ABORTED_", "BLOCKED_")):
        raise typer.Exit(code=1)


@app.command("fix-pr")
def cmd_fix_pr(
    pr_number: Annotated[int, typer.Argument(help="Pull request number to fix")],
    github_repo: Annotated[str, typer.Option("--github-repo", help="owner/repo slug")] = "",
    ticket_key: Annotated[str, typer.Option("--ticket-key", help="Associated Jira key")] = "PR-FIX",
    branch: Annotated[str | None, typer.Option("--branch", help="PR head branch name")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    repo_root: Annotated[Path, typer.Option("--repo-root", "-C")] = Path("."),
) -> None:
    """Respond to '/factory fix' PR review comments with verified follow-up commits."""
    root = repo_root.resolve()
    cfg = CodevConfig.load(root)
    ctx = _build_context(root, cfg)
    gh_slug = github_repo or os.environ.get("GITHUB_REPOSITORY", "")
    if not gh_slug:
        console.print("[red]Error:[/red] --github-repo or GITHUB_REPOSITORY is required.")
        raise typer.Exit(code=1)

    state = handle_pr_fix_command(
        ctx,
        github_repo=gh_slug,
        pr_number=pr_number,
        ticket_key=ticket_key,
        branch_name=branch,
        dry_run=dry_run,
    )
    _print_state_summary(dict(state))
    if str(state.get("status", "")).startswith(("ABORTED_", "BLOCKED_")):
        raise typer.Exit(code=1)


@app.command("handle-comment")
def cmd_handle_comment(
    comment_body: Annotated[str, typer.Option("--comment", help="Raw issue/PR comment text")],
    issue_number: Annotated[int, typer.Option("--issue-number", help="Issue or PR number")],
    is_pr: Annotated[bool, typer.Option("--is-pr", help="Whether comment was posted on a PR")] = False,
    auto_approve: Annotated[bool, typer.Option("--auto-approve", help="Skip plan approval pause")] = False,
    plan_only: Annotated[bool, typer.Option("--plan-only", help="Pause after plan generation")] = False,
    post_plan_to_jira: Annotated[bool, typer.Option("--post-plan-to-jira", help="Post generated plan onto Jira")] = False,
    actor: Annotated[str, typer.Option("--actor")] = "",
    github_repo: Annotated[str, typer.Option("--github-repo")] = "",
    ticket_hint: Annotated[str, typer.Option("--ticket-hint", help="Fallback ticket key from PR title/branch")] = "",
    repo_root: Annotated[Path, typer.Option("--repo-root", "-C")] = Path("."),
) -> None:
    """Dispatch '/factory run|approve|revise|fix' comments from GitHub Actions."""
    root = repo_root.resolve()
    cfg = CodevConfig.load(root)
    parsed = parse_slash_command(comment_body, prefixes=cfg.workflow.command_prefixes)
    if parsed is None:
        console.print("No matching Codev slash command found in comment; skipping.")
        return

    gh_slug = github_repo or os.environ.get("GITHUB_REPOSITORY", "")
    trig_actor = actor or os.environ.get("GITHUB_ACTOR", "")
    ctx = _build_context(root, cfg)

    # Verify commenter write access when GitHub client is configured
    if (
        ctx.github is not None
        and gh_slug
        and trig_actor
        and not ctx.github.has_write_access(gh_slug, trig_actor)
    ):
        console.print(f"[red]Denied:[/red] @{trig_actor} lacks write access on {gh_slug}.")
        raise typer.Exit(code=1)

    resolved_ticket = parsed.ticket_key or ticket_hint.strip().upper()
    orch = CodevOrchestrator(ctx)

    if parsed.action == "run":
        if not resolved_ticket:
            console.print("[red]Error:[/red] Missing Jira ticket key in '/factory run <KEY>'.")
            raise typer.Exit(code=1)
        state = orch.start_run(
            resolved_ticket,
            auto_approve_plan=auto_approve,
            plan_only=plan_only,
            post_plan_to_jira=post_plan_to_jira,
            trigger_actor=trig_actor,
            github_repo=gh_slug,
            trigger_issue_number=issue_number,
        )
    elif parsed.action in {"approve", "revise"}:
        if not resolved_ticket:
            console.print(f"[red]Error:[/red] Specify ticket key for '/factory {parsed.action} <KEY>'.")
            raise typer.Exit(code=1)
        state = orch.resume_run(
            resolved_ticket,
            action=parsed.action,
            actor=trig_actor,
            revision_notes=parsed.notes,
        )
    elif parsed.action == "fix":
        if not is_pr:
            console.print("[red]Error:[/red] '/factory fix' is only valid on Pull Requests.")
            raise typer.Exit(code=1)
        state = handle_pr_fix_command(
            ctx,
            github_repo=gh_slug,
            pr_number=issue_number,
            ticket_key=resolved_ticket or f"PR-{issue_number}",
        )
    else:
        return

    state_dict = dict(state)
    _write_github_outputs(state_dict)
    _print_state_summary(state_dict)
    if str(state.get("status", "")).startswith(("ABORTED_", "BLOCKED_")):
        raise typer.Exit(code=1)


@app.command("graph")
def cmd_graph(
    repo_root: Annotated[Path, typer.Option("--repo-root", "-C")] = Path("."),
    query: Annotated[str, typer.Option("--query", "-q", help="Rank symbols matching query")] = "",
    impact: Annotated[str, typer.Option("--impact", "-i", help="Analyze impact for file or symbol")] = "",
    skeleton: Annotated[str, typer.Option("--skeleton", "-s", help="Print AST skeleton for file")] = "",
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output")] = False,
) -> None:
    """Build and query the repository NetworkX CodeGraph locally."""
    root = repo_root.resolve()
    cfg = CodevConfig.load(root)
    cg = CodeGraph.build(
        root,
        scip_index_path=cfg.toolchain.scip_index_path,
        doc_globs=cfg.workflow.docs_paths,
    )

    if skeleton:
        console.print(cg.get_file_skeleton(skeleton))
        return

    if impact:
        rep = cg.impact_analysis([impact])
        console.print_json(json.dumps(asdict(rep), indent=2))
        return

    if query:
        ranked = cg.rank_symbols(query.split(), top_k=15)
        if as_json:
            console.print_json(json.dumps([{**asdict(s), "score": sc} for s, sc in ranked], indent=2))
            return
        table = Table(title=f"Top Ranked Symbols for '{query}'")
        table.add_column("Score", style="cyan")
        table.add_column("Symbol", style="bold")
        table.add_column("Location", style="green")
        for sym, sc in ranked:
            table.add_row(f"{sc:.4f}", sym.qualname, f"{sym.file}:L{sym.start_line}")
        console.print(table)
        return

    if as_json:
        console.print_json(json.dumps(cg.summary_stats(), indent=2))
        return

    stats = cg.summary_stats()
    console.print(Panel(json.dumps(stats, indent=2), title=f"CodeGraph Summary ({root.name})", expand=False))


@app.command("doctor")
def cmd_doctor(
    repo_root: Annotated[Path, typer.Option("--repo-root", "-C")] = Path("."),
) -> None:
    """Validate .codev.yml, auto-detected toolchain, Tree-sitter grammars, and credentials."""
    root = repo_root.resolve()
    cfg = CodevConfig.load(root)
    tc = detect_toolchain(root, cfg.toolchain)

    table = Table(title="Codev Environment Diagnostics")
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Details")

    table.add_row("Repository", "[green]OK[/green]", str(root))
    table.add_row(
        "Toolchain",
        "[green]OK[/green]",
        f"lang={tc.language} ({tc.package_manager}) | test={tc.test_cmd} | lint={tc.lint_cmd}",
    )

    grammars = [g for g in ("python", "typescript", "javascript", "go", "rust", "java") if get_ts_language(g)]
    table.add_row("Tree-sitter", "[green]OK[/green]", f"Loaded offline grammars: {', '.join(grammars)}")

    has_gemini = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    table.add_row(
        "Model Credentials",
        "[green]SET[/green]" if has_gemini or cfg.models.provider != "gemini" else "[yellow]MISSING[/yellow]",
        f"provider={cfg.models.provider} | GEMINI_API_KEY={'set' if has_gemini else 'not set'}",
    )
    norm_jira_url = normalize_jira_base_url(os.environ.get("JIRA_BASE_URL", ""))
    has_jira_email = bool(os.environ.get("JIRA_EMAIL", "").strip())
    has_jira = bool(norm_jira_url and os.environ.get("JIRA_API_TOKEN"))
    table.add_row(
        "Jira Credentials",
        "[green]SET[/green]" if has_jira else "[yellow]MISSING[/yellow]",
        f"base_url={norm_jira_url or '(unset)'} | email={'set' if has_jira_email else 'MISSING'}",
    )
    has_gh = bool(os.environ.get("GITHUB_TOKEN"))
    table.add_row("GitHub Token", "[green]SET[/green]" if has_gh else "[yellow]MISSING[/yellow]", "GITHUB_TOKEN")

    console.print(table)


@app.command("schema")
def cmd_schema(
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Optional path to write JSON schema")] = None,
) -> None:
    """Export JSON Schema for .codev.yml."""
    schema_txt = CodevConfig.export_json_schema_str()
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(schema_txt + "\n", encoding="utf-8")
        console.print(f"[green]Wrote JSON Schema to {output}[/green]")
    else:
        console.print(schema_txt)


@app.command("mcp")
def cmd_mcp(
    server: Annotated[Literal["codegraph", "sandbox", "jira", "github"], typer.Argument(help="MCP server to run")],
    repo_root: Annotated[Path, typer.Option("--repo-root", "-C")] = Path("."),
) -> None:
    """Run one of Codev's modular MCP servers over stdio."""
    root = repo_root.resolve()
    cfg = CodevConfig.load(root)
    citadel = Citadel(guardrails=cfg.guardrails, budgets=cfg.budgets)

    if server == "codegraph":
        cg = CodeGraph.build(root, scip_index_path=cfg.toolchain.scip_index_path)
        create_codegraph_mcp_server(cg).run()
    elif server == "sandbox":
        create_sandbox_mcp_server(root, citadel=citadel).run()
    elif server == "jira":
        create_jira_mcp_server(JiraClient(citadel=citadel), citadel=citadel).run()
    elif server == "github":
        create_github_mcp_server(GitHubClient(citadel=citadel)).run()


if __name__ == "__main__":
    app()
