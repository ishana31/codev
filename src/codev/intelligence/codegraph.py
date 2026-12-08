"""Language-agnostic CodeGraph built on NetworkX (SCIP + Tree-sitter + Fallback + Git Co-Change)."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from typing import Any

import networkx as nx

from codev.intelligence.cochange import mine_git_cochanges
from codev.intelligence.parsers import (
    ExtractedSymbol,
    ParsedFileResult,
    load_scip_index,
    parse_source_file,
)

IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "dist",
    "build",
    "target",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".codev",
    ".next",
    "vendor",
}

BINARY_OR_SKIP_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".whl",
    ".pyc",
    ".pyd",
    ".so",
    ".dll",
    ".exe",
    ".scip",
    ".lock",
}


@dataclass(slots=True)
class SymbolRecord:
    node_id: str
    name: str
    qualname: str
    kind: str
    file: str
    start_line: int
    end_line: int
    signature: str
    docstring: str = ""


@dataclass(slots=True)
class ImpactReport:
    seed_targets: list[str]
    direct_callers: list[str] = field(default_factory=list)
    transitive_dependents: list[str] = field(default_factory=list)
    impacted_files: list[str] = field(default_factory=list)
    related_test_files: list[str] = field(default_factory=list)
    related_doc_files: list[str] = field(default_factory=list)


def _is_doc_file(rel_path: str, doc_globs: list[str] | None = None) -> bool:
    patterns = doc_globs or ["README.md", "CHANGELOG.md", "docs/**/*.md", "specs/**/*.md", "adr/**/*.md"]
    lower = rel_path.lower()
    if lower.endswith((".md", ".rst", ".adoc")):
        return True
    return any(fnmatch(rel_path, pat) for pat in patterns)


def _is_test_file(rel_path: str) -> bool:
    name = PurePosixPath(rel_path).name
    parts = PurePosixPath(rel_path).parts
    if any(p in {"tests", "test", "__tests__", "spec"} for p in parts):
        return True
    return any(
        fnmatch(name, pat)
        for pat in (
            "test_*.py",
            "*_test.py",
            "*.test.*",
            "*.spec.*",
            "*_test.go",
            "*Test.java",
        )
    )


def _tokenize_identifier(text: str) -> set[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    tokens = re.findall(r"[a-zA-Z0-9]{2,}", spaced.lower())
    return set(tokens)


def _compute_pagerank(
    graph: nx.Graph,
    *,
    alpha: float = 0.85,
    personalization: dict[str, float] | None = None,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Compute Personalized PageRank via NetworkX (with pure-Python power iteration when numpy is absent)."""
    try:
        return nx.pagerank(graph, alpha=alpha, personalization=personalization, weight="weight")
    except ModuleNotFoundError:
        pass

    di = graph.to_directed()
    n = len(di)
    if n == 0:
        return {}
    if personalization is None:
        p = dict.fromkeys(di, 1.0 / n)
    else:
        total_p = sum(personalization.values()) or 1.0
        p = {node: personalization.get(node, 0.0) / total_p for node in di}

    x = dict.fromkeys(di, 1.0 / n)
    out_weights = {
        u: sum(float(data.get("weight", 1.0)) for _, _, data in di.out_edges(u, data=True))
        for u in di
    }
    dangling_nodes = [u for u, w in out_weights.items() if w == 0.0]

    for _ in range(max_iter):
        xlast = x
        x = dict.fromkeys(xlast, 0.0)
        danglesum = alpha * sum(xlast[u] for u in dangling_nodes)
        for node in x:
            for _, nbr, data in di.out_edges(node, data=True):
                w = float(data.get("weight", 1.0))
                x[nbr] += alpha * xlast[node] * (w / out_weights[node])
            x[node] += danglesum * p[node] + (1.0 - alpha) * p[node]
        err = sum(abs(x[node] - xlast[node]) for node in x)
        if err < n * tol:
            return x
    return x


class CodeGraph:
    """Polyglot repository code graph backed by NetworkX MultiDiGraph."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self.symbols: dict[str, SymbolRecord] = {}
        self.symbols_by_name: dict[str, list[str]] = defaultdict(list)
        self.files: dict[str, ParsedFileResult] = {}
        self.doc_files: list[str] = []
        self.test_files: list[str] = []
        self.scip_loaded: bool = False

    @classmethod
    def build(
        cls,
        repo_root: Path,
        *,
        scip_index_path: str | None = "index.scip",
        doc_globs: list[str] | None = None,
        max_file_bytes: int = 512_000,
    ) -> CodeGraph:
        cg = cls(repo_root)
        cg._scan_files(doc_globs=doc_globs, max_file_bytes=max_file_bytes)
        cg._wire_structural_edges()
        if scip_index_path:
            scip_file = cg.repo_root / scip_index_path
            if scip_file.is_file():
                cg._overlay_scip(scip_file)
        cg._wire_test_heuristic_edges()
        cg._wire_cochange_edges()
        return cg

    def _scan_files(self, *, doc_globs: list[str] | None, max_file_bytes: int) -> None:
        for abs_path in sorted(self.repo_root.rglob("*")):
            if not abs_path.is_file():
                continue
            rel_parts = abs_path.relative_to(self.repo_root).parts
            if any(p in IGNORED_DIRS for p in rel_parts):
                continue
            if abs_path.suffix.lower() in BINARY_OR_SKIP_EXTENSIONS:
                continue
            try:
                if abs_path.stat().st_size > max_file_bytes:
                    continue
                content = abs_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            rel_posix = PurePosixPath(*rel_parts).as_posix()
            file_node = f"file:{rel_posix}"

            if _is_doc_file(rel_posix, doc_globs):
                self.doc_files.append(rel_posix)
                self.graph.add_node(file_node, kind="doc", file=rel_posix, language="markdown")
                continue

            is_test = _is_test_file(rel_posix)
            if is_test:
                self.test_files.append(rel_posix)

            parsed = parse_source_file(rel_posix, content)
            self.files[rel_posix] = parsed
            self.graph.add_node(
                file_node,
                kind="test_file" if is_test else "file",
                file=rel_posix,
                language=parsed.language,
                tier=parsed.tier,
            )

            for sym in parsed.symbols:
                self._register_symbol(file_node, sym)

    def _register_symbol(self, file_node: str, sym: ExtractedSymbol) -> str:
        sym_id = f"sym:{sym.file}::{sym.qualname}"
        rec = SymbolRecord(
            node_id=sym_id,
            name=sym.name,
            qualname=sym.qualname,
            kind=sym.kind,
            file=sym.file,
            start_line=sym.start_line,
            end_line=sym.end_line,
            signature=sym.signature,
            docstring=sym.docstring,
        )
        self.symbols[sym_id] = rec
        self.symbols_by_name[sym.name].append(sym_id)
        self.graph.add_node(
            sym_id,
            kind="symbol",
            symbol_kind=sym.kind,
            name=sym.name,
            qualname=sym.qualname,
            file=sym.file,
            start_line=sym.start_line,
            end_line=sym.end_line,
        )
        self.graph.add_edge(file_node, sym_id, relation="DEFINES", weight=1.0)
        return sym_id

    def _wire_structural_edges(self) -> None:
        all_files = set(self.files.keys())

        for rel_path, parsed in self.files.items():
            src_file_node = f"file:{rel_path}"

            # Resolve file-to-file imports
            imported_files: set[str] = set()
            for imp in parsed.imports:
                target_file = self._resolve_import_to_file(rel_path, imp, all_files)
                if target_file and target_file != rel_path:
                    imported_files.add(target_file)
                    self.graph.add_edge(
                        src_file_node,
                        f"file:{target_file}",
                        relation="IMPORTS",
                        weight=1.2,
                    )

            # Resolve symbol calls & inheritance (prefer symbols in same file or imported files)
            for sym in parsed.symbols:
                caller_id = f"sym:{sym.file}::{sym.qualname}"
                for callee_name in sym.calls:
                    targets = self._pick_best_symbol_targets(callee_name, rel_path, imported_files)
                    for tgt_id in targets:
                        if tgt_id != caller_id:
                            self.graph.add_edge(caller_id, tgt_id, relation="CALLS", weight=1.5)
                            tgt_file = self.symbols[tgt_id].file
                            if tgt_file != rel_path:
                                self.graph.add_edge(
                                    src_file_node,
                                    f"file:{tgt_file}",
                                    relation="REFERENCES_FILE",
                                    weight=1.0,
                                )

                for base_name in sym.bases:
                    base_targets = self._pick_best_symbol_targets(base_name, rel_path, imported_files)
                    for base_id in base_targets:
                        if base_id != caller_id:
                            self.graph.add_edge(caller_id, base_id, relation="INHERITS", weight=1.5)

            # File-level top-level calls (e.g. scripts / module-level test runners)
            for callee_name in parsed.file_calls:
                for tgt_id in self._pick_best_symbol_targets(callee_name, rel_path, imported_files):
                    self.graph.add_edge(src_file_node, tgt_id, relation="CALLS", weight=1.0)

    def _pick_best_symbol_targets(
        self,
        name: str,
        current_file: str,
        imported_files: set[str],
    ) -> list[str]:
        candidates = self.symbols_by_name.get(name, [])
        if not candidates:
            return []
        same_file = [cid for cid in candidates if self.symbols[cid].file == current_file]
        if same_file:
            return same_file
        from_imports = [cid for cid in candidates if self.symbols[cid].file in imported_files]
        if from_imports:
            return from_imports
        # If unambiguous across repo, wire it directly
        if len(candidates) <= 2:
            return candidates
        return []

    def _resolve_import_to_file(
        self,
        importer_rel: str,
        imp_spec: str,
        all_files: set[str],
    ) -> str | None:
        cleaned = imp_spec.strip().strip("'\"")
        if not cleaned:
            return None

        importer_dir = PurePosixPath(importer_rel).parent

        # Relative JS/TS/Rust/Python paths
        if cleaned.startswith("."):
            rel_base = (importer_dir / cleaned).as_posix()
            norm_base = PurePosixPath(rel_base).as_posix()
            for ext in ("", ".ts", ".tsx", ".js", ".jsx", ".py", "/index.ts", "/index.js", "/__init__.py"):
                cand = f"{norm_base}{ext}"
                if cand in all_files:
                    return cand

        # Dotted module path (Python / Java / Rust "::")
        slash_path = cleaned.replace("::", "/").replace(".", "/")
        for prefix in ("", "src/"):
            for suffix in (".py", "/__init__.py", ".ts", ".js", ".go", ".rs", ".java"):
                cand = f"{prefix}{slash_path}{suffix}"
                if cand in all_files:
                    return cand
                # Also match suffix of src/<pkg>/<module>.py
                matches = [f for f in all_files if f.endswith(f"/{slash_path}{suffix}") or f == f"{slash_path}{suffix}"]
                if len(matches) == 1:
                    return matches[0]

        # Go package directory imports
        go_matches = [f for f in all_files if PurePosixPath(f).parent.as_posix().endswith(cleaned)]
        if go_matches:
            return go_matches[0]

        return None

    def _overlay_scip(self, scip_file: Path) -> None:
        """Tier 1 exact semantic overlay from SCIP index."""
        docs = load_scip_index(scip_file)
        if not docs:
            return
        self.scip_loaded = True

        scip_def_to_node: dict[str, str] = {}
        for doc in docs:
            rel = doc.relative_path
            for scip_sym, line in doc.definitions:
                matched = self._find_symbol_at_line(rel, line)
                if matched:
                    scip_def_to_node[scip_sym] = matched
                else:
                    node_id = f"sym:{rel}::{scip_sym}"
                    if node_id not in self.symbols:
                        short = scip_sym.rstrip(".#()/").split("/")[-1].split("#")[-1].strip("().")
                        rec = SymbolRecord(
                            node_id=node_id,
                            name=short or scip_sym,
                            qualname=short or scip_sym,
                            kind="scip_symbol",
                            file=rel,
                            start_line=line,
                            end_line=line,
                            signature=scip_sym,
                        )
                        self.symbols[node_id] = rec
                        self.symbols_by_name[rec.name].append(node_id)
                        self.graph.add_node(node_id, kind="symbol", file=rel, name=rec.name)
                        if f"file:{rel}" in self.graph:
                            self.graph.add_edge(f"file:{rel}", node_id, relation="DEFINES", weight=1.0)
                    scip_def_to_node[scip_sym] = node_id

        for doc in docs:
            rel = doc.relative_path
            for scip_sym, line in doc.references:
                target_node = scip_def_to_node.get(scip_sym)
                if not target_node:
                    continue
                caller_node = self._find_enclosing_symbol(rel, line) or f"file:{rel}"
                if caller_node in self.graph and caller_node != target_node:
                    self.graph.add_edge(caller_node, target_node, relation="SCIP_REF", weight=2.0)

    def _find_symbol_at_line(self, rel_path: str, line: int) -> str | None:
        for sym_id, rec in self.symbols.items():
            if rec.file == rel_path and abs(rec.start_line - line) <= 1:
                return sym_id
        return None

    def _find_enclosing_symbol(self, rel_path: str, line: int) -> str | None:
        best: SymbolRecord | None = None
        for rec in self.symbols.values():
            if (
                rec.file == rel_path
                and rec.start_line <= line <= rec.end_line
                and (best is None or (rec.end_line - rec.start_line) < (best.end_line - best.start_line))
            ):
                best = rec
        return best.node_id if best else None

    def _wire_test_heuristic_edges(self) -> None:
        """Connect test files to source files by stem naming conventions + imports."""
        src_files = [f for f in self.files if f not in self.test_files]
        for test_f in self.test_files:
            test_name = PurePosixPath(test_f).stem.lower()
            cleaned_stem = (
                test_name.removeprefix("test_")
                .removesuffix("_test")
                .removesuffix(".test")
                .removesuffix(".spec")
            )
            if not cleaned_stem:
                continue
            for src_f in src_files:
                if PurePosixPath(src_f).stem.lower() == cleaned_stem:
                    self.graph.add_edge(
                        f"file:{test_f}",
                        f"file:{src_f}",
                        relation="TESTS",
                        weight=1.5,
                    )

    def _wire_cochange_edges(self) -> None:
        for edge in mine_git_cochanges(self.repo_root):
            na = f"file:{edge.file_a}"
            nb = f"file:{edge.file_b}"
            if na in self.graph and nb in self.graph:
                self.graph.add_edge(
                    na,
                    nb,
                    relation="CO_CHANGED_WITH",
                    weight=edge.confidence,
                    shared_commits=edge.shared_commits,
                )

    def rank_symbols(
        self,
        query_terms: list[str],
        *,
        seed_files: list[str] | None = None,
        top_k: int = 25,
    ) -> list[tuple[SymbolRecord, float]]:
        """Rank repository symbols using Personalized PageRank biased toward ticket terms."""
        if not self.symbols or self.graph.number_of_nodes() == 0:
            return []

        query_tokens: set[str] = set()
        for term in query_terms:
            query_tokens.update(_tokenize_identifier(term))

        seed_file_set = {PurePosixPath(f.replace("\\", "/")).as_posix() for f in (seed_files or [])}
        personalization: dict[str, float] = {}

        for node in self.graph.nodes:
            score = 0.05
            if node.startswith("file:"):
                rel = node[5:]
                if rel in seed_file_set:
                    score += 5.0
                overlap = len(query_tokens & _tokenize_identifier(rel))
                score += overlap * 1.5
            elif node in self.symbols:
                rec = self.symbols[node]
                if rec.file in seed_file_set:
                    score += 3.0
                sym_tokens = _tokenize_identifier(rec.qualname) | _tokenize_identifier(rec.docstring)
                overlap = len(query_tokens & sym_tokens)
                score += overlap * 2.5
            personalization[node] = score

        # Build undirected/bidirectional projection so both callers and callees propagate relevance
        undirected = nx.Graph()
        for u, v, data in self.graph.edges(data=True):
            w = float(data.get("weight", 1.0))
            if undirected.has_edge(u, v):
                undirected[u][v]["weight"] += w
            else:
                undirected.add_edge(u, v, weight=w)
        for n in self.graph.nodes:
            if n not in undirected:
                undirected.add_node(n)

        pr_scores = _compute_pagerank(undirected, alpha=0.85, personalization=personalization)
        ranked = [
            (self.symbols[nid], round(score, 6))
            for nid, score in pr_scores.items()
            if nid in self.symbols and not _is_test_file(self.symbols[nid].file)
        ]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[:top_k]

    def impact_analysis(self, targets: list[str], *, max_depth: int = 3) -> ImpactReport:
        """Compute blast radius: callers, transitive dependents, mapped tests, and co-changed docs."""
        seed_nodes: set[str] = set()
        for tgt in targets:
            norm = tgt.replace("\\", "/")
            if norm in self.graph:
                seed_nodes.add(norm)
            elif f"file:{norm}" in self.graph:
                seed_nodes.add(f"file:{norm}")
                for _, succ, d in self.graph.out_edges(f"file:{norm}", data=True):
                    if d.get("relation") == "DEFINES":
                        seed_nodes.add(succ)
            elif norm in self.symbols_by_name:
                seed_nodes.update(self.symbols_by_name[norm])

        report = ImpactReport(seed_targets=sorted(seed_nodes))
        if not seed_nodes:
            return report

        direct_callers: set[str] = set()
        transitive: set[str] = set()
        impacted_files: set[str] = set()
        related_tests: set[str] = set()
        related_docs: set[str] = set()

        # Seed files themselves
        for sn in seed_nodes:
            f = self.graph.nodes[sn].get("file")
            if f:
                if _is_doc_file(f):
                    related_docs.add(f)
                elif _is_test_file(f):
                    related_tests.add(f)
                else:
                    impacted_files.add(f)

        # Reverse BFS along structural dependency edges (CALLS, IMPORTS, INHERITS, REFERENCES_FILE, TESTS, SCIP_REF)
        rev_relations = {"CALLS", "IMPORTS", "INHERITS", "REFERENCES_FILE", "TESTS", "SCIP_REF"}
        frontier = set(seed_nodes)
        visited = set(seed_nodes)

        for depth in range(1, max_depth + 1):
            next_frontier: set[str] = set()
            for node in frontier:
                for pred, _, edata in self.graph.in_edges(node, data=True):
                    rel = edata.get("relation")
                    if rel not in rev_relations:
                        continue
                    if depth == 1:
                        direct_callers.add(pred)
                    if pred not in visited:
                        visited.add(pred)
                        transitive.add(pred)
                        next_frontier.add(pred)
                    pred_file = self.graph.nodes[pred].get("file")
                    if pred_file:
                        if _is_test_file(pred_file):
                            related_tests.add(pred_file)
                        elif not _is_doc_file(pred_file):
                            impacted_files.add(pred_file)
            frontier = next_frontier
            if not frontier:
                break

        # Co-change edges from any seed or impacted file -> surface coupled .md specs & tests!
        candidate_files = set(impacted_files)
        for f in candidate_files:
            fnode = f"file:{f}"
            if fnode not in self.graph:
                continue
            for _, neighbor, edata in self.graph.out_edges(fnode, data=True):
                if edata.get("relation") == "CO_CHANGED_WITH":
                    nfile = self.graph.nodes[neighbor].get("file", "")
                    if _is_doc_file(nfile):
                        related_docs.add(nfile)
                    elif _is_test_file(nfile):
                        related_tests.add(nfile)
            # Also check test edges pointing into fnode
            for pred, _, edata in self.graph.in_edges(fnode, data=True):
                if edata.get("relation") == "TESTS":
                    tfile = self.graph.nodes[pred].get("file", "")
                    if tfile:
                        related_tests.add(tfile)

        # Keyword heuristic fallback for docs mentioning touched symbol/module names
        if not related_docs and self.doc_files:
            key_terms = {
                PurePosixPath(f).stem.lower()
                for f in impacted_files
                if len(PurePosixPath(f).stem) >= 3
            }
            for sn in seed_nodes:
                if sn in self.symbols:
                    key_terms.add(self.symbols[sn].name.lower())
            for doc_rel in self.doc_files:
                try:
                    doc_txt = (self.repo_root / doc_rel).read_text(encoding="utf-8", errors="ignore").lower()
                except OSError:
                    continue
                if any(term in doc_txt for term in key_terms):
                    related_docs.add(doc_rel)

        report.direct_callers = sorted(direct_callers)
        report.transitive_dependents = sorted(transitive)
        report.impacted_files = sorted(impacted_files)
        report.related_test_files = sorted(related_tests)
        report.related_doc_files = sorted(related_docs)
        return report

    def detect_import_cycles(self) -> list[list[str]]:
        """Detect circular import dependencies across repository files."""
        imp_graph = nx.DiGraph()
        for u, v, data in self.graph.edges(data=True):
            if data.get("relation") == "IMPORTS" and u.startswith("file:") and v.startswith("file:"):
                imp_graph.add_edge(u[5:], v[5:])
        return [cycle for cycle in nx.simple_cycles(imp_graph)]

    def get_file_skeleton(self, rel_path: str) -> str:
        """Return token-compact AST skeleton (imports + signatures + docstrings, bodies elided)."""
        norm = PurePosixPath(rel_path.replace("\\", "/")).as_posix()
        parsed = self.files.get(norm)
        if parsed is None:
            abs_p = self.repo_root / norm
            if not abs_p.is_file():
                return f"# File not found: {norm}"
            parsed = parse_source_file(norm, abs_p.read_text(encoding="utf-8", errors="ignore"))

        lines = [f"# Skeleton: {norm} ({parsed.language}, tier={parsed.tier})"]
        if parsed.imports:
            lines.append(f"# imports: {', '.join(parsed.imports[:15])}")
        for sym in parsed.symbols:
            indent = "  " * sym.qualname.count(".")
            lines.append(f"{indent}[L{sym.start_line}-L{sym.end_line}] {sym.signature}")
            if sym.docstring:
                lines.append(f'{indent}  """{sym.docstring}"""')
        if not parsed.symbols:
            lines.append("# (no structured symbols extracted)")
        return "\n".join(lines)

    def find_reusable_symbols(self, intent_or_name: str, *, top_k: int = 8) -> list[SymbolRecord]:
        """Search existing non-test codebase symbols matching an intent or function name (for Ponytail)."""
        q_tokens = _tokenize_identifier(intent_or_name)
        if not q_tokens:
            return []

        scored: list[tuple[float, SymbolRecord]] = []
        for rec in self.symbols.values():
            if _is_test_file(rec.file):
                continue
            name_tokens = _tokenize_identifier(rec.qualname)
            doc_tokens = _tokenize_identifier(rec.docstring)
            exact_bonus = 3.0 if rec.name.lower() == intent_or_name.strip().lower() else 0.0
            overlap_name = len(q_tokens & name_tokens)
            overlap_doc = len(q_tokens & doc_tokens)
            score = exact_bonus + (overlap_name * 2.0) + (overlap_doc * 0.75)
            if score > 0:
                scored.append((score, rec))

        scored.sort(key=lambda item: (-item[0], item[1].file, item[1].start_line))
        return [rec for _, rec in scored[:top_k]]

    def summary_stats(self) -> dict[str, Any]:
        tiers: dict[str, int] = defaultdict(int)
        langs: dict[str, int] = defaultdict(int)
        for pf in self.files.values():
            tiers[pf.tier] += 1
            langs[pf.language] += 1
        return {
            "files_indexed": len(self.files),
            "doc_files": len(self.doc_files),
            "test_files": len(self.test_files),
            "symbols_indexed": len(self.symbols),
            "graph_nodes": self.graph.number_of_nodes(),
            "graph_edges": self.graph.number_of_edges(),
            "scip_loaded": self.scip_loaded,
            "tiers": dict(tiers),
            "languages": dict(langs),
        }

    def to_json(self) -> str:
        payload = {
            "stats": self.summary_stats(),
            "symbols": [asdict(s) for s in self.symbols.values()],
            "doc_files": self.doc_files,
            "test_files": self.test_files,
        }
        return json.dumps(payload, indent=2)
