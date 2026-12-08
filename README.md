# Codev

**Codev** is an autonomous Jira-to-Reviewed-Pull-Request software engineering agent designed to run inside **GitHub Actions** (or locally via CLI). It ingests a Jira ticket, verifies repository affinity, builds a polyglot **NetworkX CodeGraph**, gates ambiguous tickets Socratic-style, generates a minimal **YAGNI** plan for human approval, implements code and tests with bounded self-repair, updates `.md` specs/docs, performs an independent fresh-context code review, and delivers a verified pull request.

---

## Architecture & Core Pillars

```text
GitHub Actions Trigger (workflow_dispatch | /factory comment | issue label) / Local CLI
                                        │
                                        ▼
                 ┌──────────────────────────────────────────────┐
                 │  CITADEL (Security, Scope & Budget Firewall) │
                 └──────────────────────┬───────────────────────┘
                                        ▼
                 ┌──────────────────────────────────────────────┐
                 │     LANGGRAPH CHECKPOINTED STATE MACHINE     │
                 │                                              │
                 │  1. Intake & Repo-Ticket Affinity Guard      │
                 │  2. CodeGraph (SCIP -> Tree-sitter -> rg)    │
                 │  3. Ouroboros Socratic Ambiguity Gate        │
                 │  4. Planner + Ponytail YAGNI Reuse Check     │
                 │  5. Human Plan Approval Gate (0 Idle Cost)   │
                 │  6. Coder + SafeEditor (AST Syntax Guard)    │
                 │  7. Bounded Self-Repair (Caveman Log Sieve)  │
                 │  8. Docs & Spec Sync (Git Co-Change Guided)  │
                 │  9. Fresh-Context Reviewer + Anti-Cheat Diff │
                 │ 10. Deliver: Branch + PR + Jira + Run Report │
                 └──────────────────────────────────────────────┘
```

### The 5 High-Signal Subsystems
1. **`CodeGraph` (`NetworkX` + SCIP / Tree-sitter / Fallback + Git Co-Change)**:
   - Builds a `MultiDiGraph` of definitions, imports, call paths, inheritance, test mappings, and temporal `git log` co-changes.
   - Uses **Personalized PageRank** to rank relevant symbols, computes transitive blast radius, renders token-light AST skeletons, and discovers coupled `.md` spec/ADR files automatically.
2. **`Ouroboros` (Socratic Intake & Repo-Ticket Affinity)**:
   - Blocks tickets belonging to other repositories/projects before burning tokens.
   - Converts Jira tickets (ADF descriptions, comments, linked issues, attachments) into a typed `SeedSpec`. If vague or contradictory, it posts clarifying questions to Jira and stops cleanly instead of guessing.
3. **`Ponytail` (Strict YAGNI & Symbol Reuse Enforcer)**:
   - Enforces a 5-rung minimalism ladder: queries `CodeGraph` for reusable symbols and blocks unapproved third-party dependencies or unnecessary abstractions.
4. **`Caveman` (Unified Prompt & Terminal Output Compressor)**:
   - Strips inter-agent conversational fluff and compresses verbose compiler/linter/test output (`rtk`-style)—collapsing hundreds of passing tests while retaining 100% of failing stack traces.
5. **`Citadel` (Safety, Secret, Prompt-Injection & Anti-Cheating Firewall)**:
   - Sanitizes untrusted Jira/PR text against prompt injection, blocks protected branches (`main`, `master`, `release/*`) and `--force` pushes, enforces `allow_paths`/`deny_paths` and diff/token/cost/time budgets, scans diffs for secrets, and blocks reward-hacking (deleted test assertions, `@skip`, `# noqa`, `@ts-ignore`).

---

## Quickstart (Local CLI)

### Prerequisites
- Python **3.12+** and [`uv`](https://docs.astral.sh/uv/)
- `git`

### Install & Verify
```bash
uv sync --extra dev
uv run codev doctor
```

### Common CLI Commands
```bash
# Inspect repository CodeGraph, PageRank symbols, blast radius, or AST skeletons
uv run codev graph -C /path/to/repo
uv run codev graph -C /path/to/repo --query "discount checkout"
uv run codev graph -C /path/to/repo --impact "src/pricing.py"
uv run codev graph -C /path/to/repo --skeleton "src/pricing.py"

# Dry-run a Jira ticket locally (generates plan.md, diff.patch & run-report.md without pushing)
uv run codev run PROJ-123 -C /path/to/repo --dry-run --auto-approve

# Standard run (pauses cleanly after writing .codev/runs/PROJ-123/plan.md)
uv run codev run PROJ-123 -C /path/to/repo

# Approve or revise a paused plan checkpoint
uv run codev resume PROJ-123 --action revise --notes "Reuse validate_input in utils.py"
uv run codev resume PROJ-123 --action approve

# Address review comments on an open PR
uv run codev fix-pr 42 --github-repo org/repo --ticket-key PROJ-123

# Export .codev.yml JSON Schema or launch standalone MCP stdio servers
uv run codev schema --output schema/codev.schema.json
uv run codev mcp codegraph -C /path/to/repo
```

---

## GitHub Actions Setup

### 1. Required Secrets & Token Scopes

Configure the following Repository or Organization Secrets in GitHub (**Settings → Secrets and variables → Actions**):

| Secret | Required | Description & Minimum Scopes |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | Yes (default) | Google AI Studio Gemini API key (or configure `provider: litellm` with provider API key). |
| `JIRA_BASE_URL` | Yes | Base URL of your Jira instance, e.g. `https://your-org.atlassian.net`. |
| `JIRA_EMAIL` | Jira Cloud | Account email associated with the Jira API token (leave blank for Bearer PAT on Jira Server/DC). |
| `JIRA_API_TOKEN` | Yes | Atlassian API Token (`Browse projects`, `Add comments`, `Transition issues` on allowed projects). |
| `CODEV_GITHUB_TOKEN` | Recommended | Fine-grained GitHub PAT or GitHub App token with **Repository permissions**: `Contents: Read and write`, `Pull requests: Read and write`, `Issues: Read and write`, `Metadata: Read-only`. *(Falls back to `GITHUB_TOKEN`; note a PAT/App token allows opened PRs to trigger downstream CI checks.)* |
| `SLACK_WEBHOOK_URL` | Optional | Incoming Slack webhook for PR-ready / blocked notifications. |
| `TEAMS_WEBHOOK_URL` | Optional | Microsoft Teams webhook URL. |

### 2. Add Workflow & `.codev.yml`
1. Copy [`.codev.example.yml`](.codev.example.yml) to `.codev.yml` in your repository root and set `project.allowed_jira_projects: ["YOURKEY"]`.
2. Copy [`.github/workflows/codev-caller.example.yml`](.github/workflows/codev-caller.example.yml) into `.github/workflows/codev.yml`.

### 3. Trigger Modes & Zero-Cost Plan Approval Flow
- **Manual Dispatch**: Go to **Actions → Codev Factory Trigger → Run workflow** and enter `PROJ-123`.
- **Slash Commands on Issues / PRs**:
  - `/factory run PROJ-123` — Runs intake, builds `CodeGraph`, generates `plan.md`, posts the plan for review, uploads the checkpoint artifact, and exits cleanly (zero idle runner minutes while waiting).
  - `/factory revise <feedback>` — Incorporates reviewer feedback into a revised `plan.md`.
  - `/factory approve PROJ-123` — Verifies the requester's collaborator permissions, restores the checkpoint, implements code & tests, runs self-repair + `DocsSync` + fresh `Reviewer`, opens the PR, and links/transitions Jira.
  - `/factory fix` *(on an open PR)* — Reads inline PR review comments, pushes verified follow-up commits, and replies to each thread.
- **Issue Label**: Add the `codev:run` label to any GitHub Issue containing a Jira key (`PROJ-123`).

---

## Extending Codev

### Adding New Languages or SCIP Indexers
1. **SCIP (Tier 1 Semantic Precision)**: Generate `index.scip` in CI prior to invoking Codev (e.g., `scip-python index`, `scip-typescript index`, `scip-go`, `rust-analyzer scip .`). `CodeGraph` automatically overlays `index.scip` when present.
2. **Tree-sitter (Tier 2 Universal AST)**: Add extension mappings in `src/codev/intelligence/parsers.py` (`EXTENSION_TO_LANGUAGE`). Offline wheels are pre-bundled for Python, TypeScript/TSX, JavaScript, Go, Rust, and Java, with automatic fallback to `tree-sitter-language-pack` and Tier 3 lexical/co-change analysis for custom DSLs.
3. **Custom Build/Test/Lint Commands**: Override `toolchain.build_cmd`, `test_cmd`, `lint_cmd`, `format_cmd`, or `typecheck_cmd` in `.codev.yml`.

### Swapping LLM Providers
Set `models.provider: litellm` in `.codev.yml` and configure per-role LiteLLM model strings (e.g., `anthropic/claude-sonnet-4-20250514`, `openai/gpt-4.1`, `ollama/qwen2.5-coder:32b`) so Planner, Coder, and Reviewer can each use distinct models or providers.

### Reusing Codev's MCP Servers
Codev exposes four standalone Model Context Protocol (`MCPServer`) endpoints via `codev mcp <codegraph|sandbox|jira|github>`, making its NetworkX impact analyzer and Caveman-compressed sandbox directly reusable in any MCP-compatible editor or agent host.

---

## Running Codev's Test Suite

```bash
uv run ruff check src tests
uv run mypy src
uv run pytest -v
```
