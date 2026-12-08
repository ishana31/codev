"""Phase 1 tests: Polyglot CodeGraph (SCIP + Tree-sitter + Fallback + Git Co-Change), SafeEditor, Ponytail."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from codev.intelligence import CodeGraph, EditOperationError, SafeEditor
from codev.security import GuardrailViolationError
from codev.tools import evaluate_plan_minimalism


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def test_polyglot_codegraph_pagerank_impact_cochange_and_cycles(tmp_path: Path) -> None:
    repo = tmp_path / "poly_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Dev")

    # Python core + caller + test
    (repo / "src").mkdir()
    (repo / "src" / "discounts.py").write_text(
        '''"""Pricing discount calculation utilities."""

def calculate_discount(subtotal: float, rate: float) -> float:
    """Compute discounted total given subtotal and percentage rate."""
    if rate <= 0:
        return subtotal
    return round(subtotal * (1.0 - rate), 2)
''',
        encoding="utf-8",
    )
    (repo / "src" / "checkout.py").write_text(
        '''from src.discounts import calculate_discount

class CheckoutService:
    def finalize_order(self, amount: float) -> float:
        return calculate_discount(amount, 0.10)
''',
        encoding="utf-8",
    )
    (repo / "tests").mkdir()
    (repo / "tests" / "test_discounts.py").write_text(
        '''from src.discounts import calculate_discount

def test_calculate_discount():
    assert calculate_discount(100.0, 0.1) == 90.0
''',
        encoding="utf-8",
    )

    # TypeScript module + unsupported custom DSL (.rules) for Tier 3 fallback
    (repo / "web").mkdir()
    (repo / "web" / "cart.ts").write_text(
        '''export function formatCurrency(cents: number): string {
  return `$${(cents / 100).toFixed(2)}`;
}
''',
        encoding="utf-8",
    )
    (repo / "rules").mkdir()
    (repo / "rules" / "promo.dsl").write_text(
        '''func evaluatePromo(cartTotal) {
    return applyTier(cartTotal)
}
''',
        encoding="utf-8",
    )

    # Spec markdown file co-changed in git commits alongside src/discounts.py
    (repo / "specs").mkdir()
    (repo / "specs" / "pricing-spec.md").write_text(
        "# Pricing Spec\n\nDiscount rates apply linearly to positive subtotals.\n",
        encoding="utf-8",
    )

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "feat: initial checkout and pricing")

    # Second commit co-changing src/discounts.py and specs/pricing-spec.md
    (repo / "src" / "discounts.py").write_text(
        (repo / "src" / "discounts.py").read_text(encoding="utf-8") + "\nMAX_RATE = 0.80\n",
        encoding="utf-8",
    )
    (repo / "specs" / "pricing-spec.md").write_text(
        "# Pricing Spec\n\nDiscount rates apply linearly up to MAX_RATE (80%).\n",
        encoding="utf-8",
    )
    _git(repo, "add", "src/discounts.py", "specs/pricing-spec.md")
    _git(repo, "commit", "-m", "feat: cap discount rate and update spec")

    # Optional Tier 1 SCIP JSON overlay fixture
    scip_payload = {
        "documents": [
            {
                "relative_path": "src/discounts.py",
                "occurrences": [
                    {"range": [2, 4, 22], "symbol": "scip-python pkg src/discounts#calculate_discount().", "symbol_roles": 1}
                ],
            },
            {
                "relative_path": "src/checkout.py",
                "occurrences": [
                    {"range": [4, 15, 33], "symbol": "scip-python pkg src/discounts#calculate_discount().", "symbol_roles": 0}
                ],
            },
        ]
    }
    (repo / "index.scip").write_text(json.dumps(scip_payload), encoding="utf-8")

    cg = CodeGraph.build(repo)
    stats = cg.summary_stats()
    assert stats["scip_loaded"] is True
    assert stats["tiers"]["tree-sitter"] >= 4
    assert stats["tiers"]["fallback"] >= 1  # rules/promo.dsl

    # PageRank ranks calculate_discount / CheckoutService at the top for discount queries
    ranked = cg.rank_symbols(["discount", "subtotal", "checkout"], top_k=5)
    top_names = [sym.name for sym, _ in ranked]
    assert "calculate_discount" in top_names

    # Impact analysis finds caller (src/checkout.py), mapped test (tests/test_discounts.py), AND co-changed spec!
    impact = cg.impact_analysis(["src/discounts.py"])
    assert "src/checkout.py" in impact.impacted_files
    assert "tests/test_discounts.py" in impact.related_test_files
    assert "specs/pricing-spec.md" in impact.related_doc_files

    # Skeleton view keeps signature & docstring, omits body calculation
    skeleton = cg.get_file_skeleton("src/discounts.py")
    assert "def calculate_discount(subtotal: float, rate: float) -> float:" in skeleton
    assert "Compute discounted total" in skeleton
    assert "round(subtotal" not in skeleton

    # Ponytail audit flags duplicate existing symbol & blocks unapproved dependency
    audit = evaluate_plan_minimalism(
        cg,
        proposed_new_files=[],
        proposed_new_symbols=["calculate_discount"],
        proposed_new_dependencies=["money-lib"],
        allow_new_dependencies=False,
    )
    assert audit.approved is False
    assert any("calculate_discount" in w for w in audit.warnings)
    assert any("money-lib" in w for w in audit.warnings)

    # Circular import detection
    (repo / "src" / "cycle_a.py").write_text("import src.cycle_b\n", encoding="utf-8")
    (repo / "src" / "cycle_b.py").write_text("import src.cycle_a\n", encoding="utf-8")
    cg_cycled = CodeGraph.build(repo)
    cycles = cg_cycled.detect_import_cycles()
    assert any({"src/cycle_a.py", "src/cycle_b.py"}.issubset(set(c)) for c in cycles)


def test_safe_editor_validates_syntax_and_paths(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    target = tmp_path / "src" / "math_ops.py"
    target.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")

    editor = SafeEditor(tmp_path)
    span = editor.read_span("src/math_ops.py", 1, 5)
    assert "1: def add" in span

    # Syntax-invalid edit is rejected before touching disk
    with pytest.raises(EditOperationError, match="syntax errors"):
        editor.search_replace(
            "src/math_ops.py",
            "    return a + b",
            "    return (a + b",  # unclosed paren!
        )
    assert target.read_text(encoding="utf-8").endswith("return a + b\n")

    # Valid surgical edit succeeds and returns unified diff
    res = editor.search_replace(
        "src/math_ops.py",
        "    return a + b",
        "    return int(a + b)",
    )
    assert "+    return int(a + b)" in res.diff
    assert "int(a + b)" in target.read_text(encoding="utf-8")

    # Citadel blocks writing to .github/workflows
    with pytest.raises(GuardrailViolationError):
        editor.write_file(".github/workflows/hack.yml", "name: bad\n")
