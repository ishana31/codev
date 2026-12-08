"""Modular MCP (Model Context Protocol v2) tool servers for Jira, GitHub, CodeGraph, and Sandbox."""

from __future__ import annotations

from collections.abc import Coroutine
from dataclasses import asdict
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from codev.integrations.github import GitHubClient
from codev.integrations.jira import JiraClient
from codev.intelligence.codegraph import CodeGraph
from codev.intelligence.editor import SafeEditor
from codev.observability import RunLedger
from codev.security.citadel import Citadel
from codev.tools.shell import SafeShellRunner


def run_in_memory_coro[T](coro: Coroutine[Any, Any, T]) -> T:
    """Drive a non-yielding in-memory MCP coroutine without opening OS loopback sockets."""
    try:
        coro.send(None)
    except StopIteration as stop:
        val: T = stop.value
        return val
    finally:
        coro.close()
    raise RuntimeError("Coroutine yielded unexpectedly; run inside an async event loop.")


def create_jira_mcp_server(
    jira_client: JiraClient,
    citadel: Citadel | None = None,
) -> MCPServer:
    """Expose Jira ticket intake, commenting, and transitions via MCP."""
    sec = citadel or jira_client.citadel
    mcp = MCPServer("codev-jira")

    @mcp.tool()
    async def get_jira_ticket(issue_key: str) -> dict[str, Any]:
        """Fetch structured Jira ticket details, comments, links, and attachments."""
        ticket = jira_client.fetch_ticket(issue_key)
        raw = asdict(ticket)
        raw["description"] = sec.sanitize_untrusted_text(
            ticket.description, source=f"jira:{ticket.key}"
        ).clean_text
        return raw

    @mcp.tool()
    async def add_jira_comment(issue_key: str, body: str) -> str:
        """Post a markdown comment on a Jira ticket."""
        return jira_client.post_comment(issue_key, body)

    @mcp.tool()
    async def transition_jira_ticket(issue_key: str, status_name: str) -> bool:
        """Move a Jira ticket to a target workflow status if available."""
        return jira_client.transition_issue(issue_key, status_name)

    return mcp


def create_github_mcp_server(github_client: GitHubClient) -> MCPServer:
    """Expose idempotent PR management and review comment tools via MCP."""
    mcp = MCPServer("codev-github")

    @mcp.tool()
    async def upsert_pull_request(
        repo_full_name: str,
        head_branch: str,
        base_branch: str,
        title: str,
        body: str,
        draft: bool = False,
    ) -> dict[str, Any]:
        """Create or update an open GitHub pull request idempotently."""
        pr = github_client.upsert_pull_request(
            repo_full_name=repo_full_name,
            head_branch=head_branch,
            base_branch=base_branch,
            title=title,
            body=body,
            draft=draft,
        )
        return asdict(pr)

    @mcp.tool()
    async def list_pr_review_comments(repo_full_name: str, pr_number: int) -> list[dict[str, Any]]:
        """Fetch inline and issue review comments on a pull request."""
        return [asdict(c) for c in github_client.fetch_pr_review_comments(repo_full_name, pr_number)]

    @mcp.tool()
    async def reply_pr_review_comment(
        repo_full_name: str,
        pr_number: int,
        comment_id: int,
        body: str,
    ) -> int:
        """Reply to a specific inline PR review comment."""
        return github_client.reply_to_review_comment(repo_full_name, pr_number, comment_id, body)

    return mcp


def create_codegraph_mcp_server(codegraph: CodeGraph) -> MCPServer:
    """Expose NetworkX CodeGraph symbol search, skeletons, PageRank, and blast radius via MCP."""
    mcp = MCPServer("codev-codegraph")

    @mcp.tool()
    async def rank_relevant_symbols(query_terms: list[str], top_k: int = 15) -> list[dict[str, Any]]:
        """Rank top repository symbols for query terms using Personalized PageRank."""
        ranked = codegraph.rank_symbols(query_terms, top_k=top_k)
        return [{**asdict(sym), "pagerank": score} for sym, score in ranked]

    @mcp.tool()
    async def analyze_impact(targets: list[str], max_depth: int = 3) -> dict[str, Any]:
        """Return callers, impacted files, mapped test files, and co-changed docs for targets."""
        return asdict(codegraph.impact_analysis(targets, max_depth=max_depth))

    @mcp.tool()
    async def get_file_skeleton(rel_path: str) -> str:
        """Read compact AST signature skeleton of a repository file."""
        return codegraph.get_file_skeleton(rel_path)

    @mcp.tool()
    async def find_reusable_symbols(intent_or_name: str, top_k: int = 8) -> list[dict[str, Any]]:
        """Find existing symbols in the codebase to reuse instead of writing new code (Ponytail)."""
        return [asdict(s) for s in codegraph.find_reusable_symbols(intent_or_name, top_k=top_k)]

    return mcp


def create_sandbox_mcp_server(
    repo_root: Path,
    citadel: Citadel | None = None,
    ledger: RunLedger | None = None,
) -> MCPServer:
    """Expose safe file editing and Caveman-compressed shell execution via MCP."""
    sec = citadel or Citadel()
    run_ledger = ledger or RunLedger()
    editor = SafeEditor(repo_root, citadel=sec)
    shell = SafeShellRunner(repo_root, citadel=sec, ledger=run_ledger)
    mcp = MCPServer("codev-sandbox")

    @mcp.tool()
    async def read_file_span(rel_path: str, start_line: int = 1, end_line: int = 200) -> str:
        """Read numbered line span from an allowed repository file."""
        return editor.read_span(rel_path, start_line=start_line, end_line=end_line)

    @mcp.tool()
    async def patch_file(rel_path: str, search_block: str, replace_block: str) -> dict[str, Any]:
        """Apply exact search-replace edit verified by Citadel and Tree-sitter syntax check."""
        res = editor.search_replace(rel_path, search_block, replace_block)
        return asdict(res)

    @mcp.tool()
    async def create_or_overwrite_file(
        rel_path: str,
        content: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Create or overwrite a repository file after Citadel and syntax checks."""
        res = editor.write_file(rel_path, content, overwrite=overwrite)
        return asdict(res)

    @mcp.tool()
    async def run_command(command: str, timeout_seconds: int = 180) -> dict[str, Any]:
        """Run build, lint, or test command in workspace with Caveman log compression."""
        res = shell.run(command, timeout_seconds=timeout_seconds)
        return asdict(res)

    return mcp
