"""Ponytail: Strict YAGNI Decision Ladder & CodeGraph symbol-reuse advisor."""

from __future__ import annotations

from dataclasses import dataclass, field

from codev.intelligence.codegraph import CodeGraph, SymbolRecord


@dataclass(slots=True)
class ReuseCandidate:
    symbol: str
    file: str
    line: int
    signature: str


@dataclass(slots=True)
class PonytailAudit:
    approved: bool
    reusable_matches: list[ReuseCandidate] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def ponytail_system_directive() -> str:
    """Return the 5-rung Ponytail YAGNI Decision Ladder prompt directive."""
    return (
        "PONYTAIL YAGNI LADDER (Mandatory before proposing any code):\n"
        "1. Need to exist? If ticket works without it, write nothing.\n"
        "2. Already in codebase? Reuse or extend existing symbol from CodeGraph.\n"
        "3. In standard library? Use stdlib over custom helpers.\n"
        "4. In installed lockfile deps? Use existing deps; NEVER add new packages unless explicitly required.\n"
        "5. Minimal lines? Prefer direct, flat code over new classes, wrappers, or abstractions."
    )


def evaluate_plan_minimalism(
    codegraph: CodeGraph,
    *,
    proposed_new_files: list[str],
    proposed_new_symbols: list[str],
    proposed_new_dependencies: list[str] | None = None,
    allow_new_dependencies: bool = False,
) -> PonytailAudit:
    """Audit a proposed plan against existing CodeGraph symbols and YAGNI constraints."""
    warnings: list[str] = []
    matches: list[ReuseCandidate] = []
    approved = True

    deps = proposed_new_dependencies or []
    if deps and not allow_new_dependencies:
        approved = False
        warnings.append(
            f"Ponytail blocked unapproved new dependencies: {', '.join(deps)}. "
            "Use stdlib or already-installed packages."
        )

    # Check if proposed new symbols duplicate existing functions/classes in CodeGraph
    seen_nodes: set[str] = set()
    for sym_query in proposed_new_symbols:
        found: list[SymbolRecord] = codegraph.find_reusable_symbols(sym_query, top_k=3)
        for rec in found:
            if rec.node_id not in seen_nodes:
                seen_nodes.add(rec.node_id)
                matches.append(
                    ReuseCandidate(
                        symbol=rec.qualname,
                        file=rec.file,
                        line=rec.start_line,
                        signature=rec.signature,
                    )
                )
        if any(r.name.lower() == sym_query.strip().lower() for r in found):
            warnings.append(
                f"Proposed new symbol '{sym_query}' matches existing symbol in "
                f"{found[0].file}:L{found[0].start_line} — prefer reusing or extending it."
            )

    non_test_new_files = [
        f for f in proposed_new_files if "test" not in f.lower() and not f.endswith(".md")
    ]
    if len(non_test_new_files) > 3:
        warnings.append(
            f"Plan creates {len(non_test_new_files)} new source files ({', '.join(non_test_new_files[:4])}); "
            "verify existing modules cannot host this change cleanly."
        )

    return PonytailAudit(
        approved=approved,
        reusable_matches=matches,
        warnings=warnings,
    )
