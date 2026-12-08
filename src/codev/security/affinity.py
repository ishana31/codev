"""Repo-Ticket Affinity Guard: Ensures a Jira ticket actually belongs to the target repository."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from codev.config.schema import ProjectConfig
from codev.intelligence.codegraph import CodeGraph

if TYPE_CHECKING:
    from codev.integrations.jira import JiraTicket

PATH_TOKEN_RE = re.compile(r"\b(?:[A-Za-z0-9_\-]+/)+[A-Za-z0-9_\-\.]+\.[A-Za-z0-9]+\b")
REPO_URL_RE = re.compile(r"github\.com/([A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+)", re.IGNORECASE)


@dataclass(slots=True)
class AffinityVerdict:
    matched: bool
    confidence: float
    reasons: list[str] = field(default_factory=list)


def check_repo_ticket_affinity(
    ticket: JiraTicket,
    codegraph: CodeGraph,
    project_cfg: ProjectConfig | None = None,
    github_repo_full_name: str | None = None,
) -> AffinityVerdict:
    """Verify deterministic and CodeGraph-grounded affinity between Jira ticket and target repository."""
    cfg = project_cfg or ProjectConfig()
    reasons: list[str] = []

    # 1. Explicit Jira project key allowlist
    if cfg.allowed_jira_projects:
        allowed_upper = {k.strip().upper() for k in cfg.allowed_jira_projects}
        if ticket.project_key.upper() not in allowed_upper:
            return AffinityVerdict(
                matched=False,
                confidence=1.0,
                reasons=[
                    f"Ticket project '{ticket.project_key}' is not in allowed_jira_projects "
                    f"({sorted(allowed_upper)})."
                ],
            )
        reasons.append(f"Project key '{ticket.project_key}' matches allowlist.")

    # 2. Required Jira components / labels
    if cfg.required_components:
        req_comp = {c.lower() for c in cfg.required_components}
        ticket_comp = {c.lower() for c in ticket.components}
        if not (req_comp & ticket_comp):
            return AffinityVerdict(
                matched=False,
                confidence=0.95,
                reasons=[
                    f"Ticket components {ticket.components} do not match required_components "
                    f"{cfg.required_components}."
                ],
            )

    if cfg.required_labels:
        req_lbl = {lb.lower() for lb in cfg.required_labels}
        ticket_lbl = {lb.lower() for lb in ticket.labels}
        if not (req_lbl & ticket_lbl):
            return AffinityVerdict(
                matched=False,
                confidence=0.95,
                reasons=[
                    f"Ticket labels {ticket.labels} do not match required_labels {cfg.required_labels}."
                ],
            )

    corpus = "\n".join(
        [
            ticket.summary,
            ticket.description,
            " ".join(ticket.components),
            " ".join(ticket.labels),
            *(c.body for c in ticket.comments),
        ]
    )
    corpus_lower = corpus.lower()

    # 3. Explicit GitHub URL pointing to a DIFFERENT repository
    if github_repo_full_name:
        expected_repo = github_repo_full_name.strip().lower().removesuffix(".git")
        mentioned_repos = {
            m.group(1).lower().removesuffix(".git") for m in REPO_URL_RE.finditer(corpus)
        }
        if mentioned_repos and expected_repo not in mentioned_repos:
            return AffinityVerdict(
                matched=False,
                confidence=0.95,
                reasons=[
                    f"Ticket explicitly references GitHub repo(s) {sorted(mentioned_repos)}, "
                    f"not target repo '{github_repo_full_name}'."
                ],
            )

    # 4. Negative sibling repository check
    repo_name = (
        cfg.name
        or (github_repo_full_name.split("/")[-1] if github_repo_full_name else codegraph.repo_root.name)
    ).lower()
    for sibling in cfg.sibling_repos:
        sib_low = sibling.strip().lower()
        if sib_low and sib_low in corpus_lower and repo_name not in corpus_lower:
            return AffinityVerdict(
                matched=False,
                confidence=0.9,
                reasons=[
                    f"Ticket mentions sibling repository '{sibling}' without mentioning '{repo_name}'."
                ],
            )

    # 5. Grounding against CodeGraph files, symbols, and repo keywords
    positive_hits: list[str] = []
    if repo_name and len(repo_name) >= 3 and repo_name in corpus_lower:
        positive_hits.append(f"repo_name:{repo_name}")

    for kw in cfg.repo_keywords:
        if kw.lower() in corpus_lower:
            positive_hits.append(f"keyword:{kw}")

    known_files = set(codegraph.files.keys()) | set(codegraph.doc_files)
    known_basenames = {PurePosixPath(f).name.lower() for f in known_files}

    mentioned_paths = PATH_TOKEN_RE.findall(corpus)
    missing_paths: list[str] = []
    for mp in mentioned_paths:
        norm_mp = mp.replace("\\", "/").lstrip("./")
        if norm_mp in known_files or PurePosixPath(norm_mp).name.lower() in known_basenames:
            positive_hits.append(f"path:{norm_mp}")
        else:
            missing_paths.append(norm_mp)

    for sym_name in codegraph.symbols_by_name:
        if len(sym_name) >= 4 and re.search(rf"\b{re.escape(sym_name)}\b", corpus):
            positive_hits.append(f"symbol:{sym_name}")
            if len(positive_hits) >= 5:
                break

    # If ticket explicitly names multiple file paths and 100% are foreign to this repo (with 0 symbol/keyword hits)
    if cfg.repo_affinity_strict and missing_paths and not positive_hits:
        return AffinityVerdict(
            matched=False,
            confidence=0.85,
            reasons=[
                f"Ticket references file paths absent from this repository ({missing_paths[:4]}) "
                "and matches zero repository symbols or keywords."
            ],
        )

    if positive_hits:
        reasons.append(f"Codebase affinity hits: {', '.join(positive_hits[:5])}")
        return AffinityVerdict(matched=True, confidence=0.9, reasons=reasons)

    # Permissive pass when ticket uses general domain language and passed project/component filters
    reasons.append("Passed project/component checks (no conflicting repository signals).")
    return AffinityVerdict(matched=True, confidence=0.65, reasons=reasons)
