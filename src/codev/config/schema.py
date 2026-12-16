"""Configuration schema for .codev.yml with Pydantic v2 validation and JSON Schema export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, description="Optional canonical repository/service name.")
    allowed_jira_projects: list[str] = Field(
        default_factory=list,
        description="Allowlist of Jira project keys permitted for this repository (e.g. ['PROJ']).",
    )
    required_components: list[str] = Field(
        default_factory=list,
        description="Optional Jira components required for repo affinity.",
    )
    required_labels: list[str] = Field(
        default_factory=list,
        description="Optional Jira labels required for repo affinity.",
    )
    repo_keywords: list[str] = Field(
        default_factory=list,
        description="Domain keywords, service names, or paths identifying this repo.",
    )
    sibling_repos: list[str] = Field(
        default_factory=list,
        description="Names of other repositories; explicit primary target match aborts run.",
    )
    repo_affinity_strict: bool = Field(
        default=True,
        description="Stop run if Jira ticket appears to target another repository.",
    )


class RoleModelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intake: str = Field(
        default="gemini-3.5-flash-lite",
        description="Fast model for Ouroboros intake & triage.",
    )
    planner: str = Field(
        default="gemini-4-carbon",
        description="Strong reasoning model for planning.",
    )
    coder: str = Field(
        default="gemini-4-neon",
        description="High-precision model for coding & repair.",
    )
    reviewer: str = Field(
        default="gemini-4-carbon",
        description="Model for independent fresh-context diff review.",
    )


class ModelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["gemini", "litellm", "mock"] = Field(
        default="gemini",
        description="Primary model backend ('gemini' uses google-genai; 'litellm' supports OpenAI/Anthropic/Ollama/etc.).",
    )
    roles: RoleModelsConfig = Field(default_factory=RoleModelsConfig)
    fallbacks: list[str] = Field(
        default_factory=lambda: ["gemini-3.8-flash", "gemini-3.5-flash-lite"],
        description="Automatic fallback model identifiers if the primary role model is unavailable.",
    )
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)


class ToolchainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    language: str = Field(default="auto", description="Primary repo language or 'auto'.")
    package_manager: str = Field(default="auto", description="Detected or explicit package manager.")
    build_cmd: str | None = Field(default="auto", description="Build command ('auto' or null to skip).")
    test_cmd: str | None = Field(default="auto", description="Test runner command ('auto' or explicit).")
    lint_cmd: str | None = Field(default="auto", description="Linter command ('auto' or null to skip).")
    format_cmd: str | None = Field(default="auto", description="Formatter check/run command.")
    typecheck_cmd: str | None = Field(default="auto", description="Static typecheck command.")
    scip_index_path: str | None = Field(
        default="index.scip",
        description="Optional path to precomputed SCIP index relative to repo root.",
    )


class WorkflowConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command_prefixes: list[str] = Field(
        default_factory=lambda: ["/factory", "/codev"],
        description="Slash commands recognized in GitHub issue/PR comments.",
    )
    require_plan_approval: bool = Field(
        default=True,
        description="Pause after writing plan.md until approved via GitHub Environment gate or /factory approve.",
    )
    post_plan_to_jira: bool = Field(
        default=False,
        description="Post the generated implementation plan as a Jira comment while awaiting approval.",
    )
    ambiguity_threshold: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Ouroboros ambiguity threshold above which Codev asks clarifying questions on Jira.",
    )
    max_repair_iterations: int = Field(
        default=4,
        ge=1,
        le=15,
        description="Hard cap on build/lint/test self-repair loops.",
    )
    max_review_bounces: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum times Reviewer can send diff back to Coder.",
    )
    branch_prefix: str = Field(default="feature", description="Prefix for generated git branches.")
    transition_jira_on_pr: str | None = Field(
        default=None,
        description="Optional Jira status name to transition ticket into once PR opens (e.g. 'In Review').",
    )
    docs_paths: list[str] = Field(
        default_factory=lambda: [
            "README.md",
            "CHANGELOG.md",
            "docs/**/*.md",
            "specs/**/*.md",
            "adr/**/*.md",
        ],
        description="Glob patterns for documentation and specification files.",
    )
    artifacts_dir: str = Field(
        default=".codev/runs",
        description="Directory where plans, checkpoints, and run reports are stored.",
    )


class BudgetsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_tokens_per_run: int = Field(default=800_000, ge=1_000)
    max_cost_usd: float = Field(default=6.00, gt=0.0)
    max_wall_time_minutes: float = Field(default=30.0, gt=0.1)
    max_files_changed: int = Field(default=25, ge=1)
    max_diff_lines: int = Field(default=2_500, ge=10)


class GuardrailsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protected_branches: list[str] = Field(
        default_factory=lambda: ["main", "master", "production", "prod", "develop", "release/*"],
    )
    allow_paths: list[str] = Field(
        default_factory=lambda: ["**"],
        description="Allowed file globs (evaluated before deny_paths).",
    )
    deny_paths: list[str] = Field(
        default_factory=lambda: [
            ".github/workflows/**",
            "**/.env",
            "**/.env.*",
            "**/secrets/**",
            "**/*.pem",
            "**/*.key",
            "poetry.lock",
            "uv.lock",
            "package-lock.json",
            "pnpm-lock.yaml",
            "yarn.lock",
            "Cargo.lock",
            "go.sum",
        ],
        description="Forbidden file globs unless explicitly unlocked.",
    )
    allow_new_dependencies: bool = Field(
        default=False,
        description="Ponytail guardrail: forbid adding third-party dependencies unless ticket explicitly requires it.",
    )
    block_test_assertion_deletion: bool = Field(
        default=True,
        description="Flag diffs that delete assertions or add skip markers in existing tests.",
    )
    block_lint_suppression: bool = Field(
        default=True,
        description="Flag newly added noqa / type: ignore / eslint-disable / ts-ignore directives.",
    )


class NotificationsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slack_webhook_env: str = Field(default="SLACK_WEBHOOK_URL")
    teams_webhook_env: str = Field(default="TEAMS_WEBHOOK_URL")


class CodevConfig(BaseModel):
    """Root configuration model loaded from .codev.yml (with sensible defaults)."""

    model_config = ConfigDict(extra="forbid")

    version: int = Field(default=1, ge=1, le=1)
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    toolchain: ToolchainConfig = Field(default_factory=ToolchainConfig)
    workflow: WorkflowConfig = Field(default_factory=WorkflowConfig)
    budgets: BudgetsConfig = Field(default_factory=BudgetsConfig)
    guardrails: GuardrailsConfig = Field(default_factory=GuardrailsConfig)
    notifications: NotificationsConfig = Field(default_factory=NotificationsConfig)

    @classmethod
    def load(cls, repo_root: Path, config_filename: str = ".codev.yml") -> CodevConfig:
        """Load configuration from repo_root/.codev.yml (or .codev.yaml), or return defaults."""
        candidates = [repo_root / config_filename, repo_root / ".codev.yaml"]
        for path in candidates:
            if path.is_file():
                raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                if not isinstance(raw, dict):
                    raise ValueError(f"Invalid configuration in {path}: expected a YAML mapping.")
                return cls.model_validate(raw)
        return cls()

    @classmethod
    def export_json_schema(cls) -> dict[str, Any]:
        """Export JSON Schema for IDE autocomplete and CI validation."""
        return cls.model_json_schema()

    @classmethod
    def export_json_schema_str(cls) -> str:
        return json.dumps(cls.export_json_schema(), indent=2)
