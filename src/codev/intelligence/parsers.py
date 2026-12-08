"""Tier 1 (SCIP), Tier 2 (Tree-sitter AST), and Tier 3 (Regex/rg fallback) code parsers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tree_sitter

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
}

DEFINITION_NODE_TYPES: dict[str, str] = {
    "function_definition": "function",
    "async_function_definition": "function",
    "function_declaration": "function",
    "generator_function_declaration": "function",
    "function_item": "function",
    "method_definition": "method",
    "method_declaration": "method",
    "class_definition": "class",
    "class_declaration": "class",
    "interface_declaration": "interface",
    "type_alias_declaration": "type",
    "struct_item": "class",
    "enum_item": "type",
    "trait_item": "interface",
}

CALL_NODE_TYPES = {
    "call",
    "call_expression",
    "method_invocation",
    "new_expression",
}

IMPORT_NODE_TYPES = {
    "import_statement",
    "import_from_statement",
    "import_declaration",
    "import_spec",
    "use_declaration",
}

_LANGUAGE_CACHE: dict[str, tree_sitter.Language | None] = {}


@dataclass(slots=True)
class ExtractedSymbol:
    name: str
    qualname: str
    kind: str
    file: str
    start_line: int
    end_line: int
    signature: str
    docstring: str = ""
    calls: list[str] = field(default_factory=list)
    bases: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ParsedFileResult:
    file: str
    language: str
    tier: str  # "scip" | "tree-sitter" | "fallback"
    symbols: list[ExtractedSymbol] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    file_calls: list[str] = field(default_factory=list)
    has_syntax_error: bool = False
    syntax_error_lines: list[int] = field(default_factory=list)


def get_ts_language(lang_name: str) -> tree_sitter.Language | None:
    """Load offline precompiled Tree-sitter Language wheel, with dynamic pack fallback."""
    if lang_name in _LANGUAGE_CACHE:
        return _LANGUAGE_CACHE[lang_name]

    loaded: tree_sitter.Language | None = None
    try:
        if lang_name == "python":
            import tree_sitter_python

            loaded = tree_sitter.Language(tree_sitter_python.language())
        elif lang_name == "javascript":
            import tree_sitter_javascript

            loaded = tree_sitter.Language(tree_sitter_javascript.language())
        elif lang_name == "typescript":
            import tree_sitter_typescript

            loaded = tree_sitter.Language(tree_sitter_typescript.language_typescript())
        elif lang_name == "tsx":
            import tree_sitter_typescript

            loaded = tree_sitter.Language(tree_sitter_typescript.language_tsx())
        elif lang_name == "go":
            import tree_sitter_go

            loaded = tree_sitter.Language(tree_sitter_go.language())
        elif lang_name == "rust":
            import tree_sitter_rust

            loaded = tree_sitter.Language(tree_sitter_rust.language())
        elif lang_name == "java":
            import tree_sitter_java

            loaded = tree_sitter.Language(tree_sitter_java.language())
        else:
            import tree_sitter_language_pack as tslp

            loaded = tslp.get_language(lang_name)
    except Exception:
        loaded = None

    _LANGUAGE_CACHE[lang_name] = loaded
    return loaded


def check_syntax(rel_path: str, content: str) -> tuple[bool, list[str]]:
    """Validate syntax with Tree-sitter when a grammar is available. Returns (ok, error_messages)."""
    suffix = Path(rel_path).suffix.lower()
    lang_name = EXTENSION_TO_LANGUAGE.get(suffix)
    if not lang_name:
        return True, []

    ts_lang = get_ts_language(lang_name)
    if ts_lang is None:
        return True, []

    parser = tree_sitter.Parser(ts_lang)
    tree = parser.parse(content.encode("utf-8", errors="replace"))
    if not tree.root_node.has_error:
        return True, []

    errors: list[str] = []
    _collect_error_nodes(tree.root_node, errors)
    return False, errors[:8]


def _collect_error_nodes(node: tree_sitter.Node, out: list[str]) -> None:
    if len(out) >= 8:
        return
    if node.type == "ERROR" or node.is_missing:
        line = node.start_point[0] + 1
        col = node.start_point[1] + 1
        snippet = (node.text or b"").decode("utf-8", errors="replace").splitlines()
        preview = snippet[0][:60] if snippet else node.type
        out.append(f"Syntax error at line {line}, col {col} near `{preview}`")
        return
    for child in node.children:
        if child.has_error:
            _collect_error_nodes(child, out)


def parse_source_file(rel_path: str, content: str) -> ParsedFileResult:
    """Parse a file with Tree-sitter (Tier 2) or regex/lexical heuristics (Tier 3 fallback)."""
    suffix = Path(rel_path).suffix.lower()
    lang_name = EXTENSION_TO_LANGUAGE.get(suffix)
    if lang_name:
        ts_lang = get_ts_language(lang_name)
        if ts_lang is not None:
            return _parse_with_treesitter(rel_path, lang_name, ts_lang, content)
    return _parse_with_fallback(rel_path, suffix.lstrip(".") or "text", content)


def _node_text(node: tree_sitter.Node | None, src_bytes: bytes) -> str:
    if node is None:
        return ""
    return src_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _extract_identifier_name(node: tree_sitter.Node, src_bytes: bytes) -> str:
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return _node_text(name_node, src_bytes).strip()
    for child in node.children:
        if child.type in {"identifier", "type_identifier", "property_identifier", "field_identifier"}:
            return _node_text(child, src_bytes).strip()
    return ""


def _extract_signature_line(node: tree_sitter.Node, lines: list[str]) -> str:
    start_idx = node.start_point[0]
    if start_idx >= len(lines):
        return ""
    # Capture up to body start or 3 lines for multi-line signatures
    sig_lines: list[str] = []
    for i in range(start_idx, min(len(lines), start_idx + 4)):
        raw = lines[i].strip()
        sig_lines.append(raw)
        if raw.endswith((":", "{", ";")):
            break
    joined = " ".join(sig_lines)
    if joined.endswith("{"):
        joined = joined[:-1].rstrip()
    return joined[:220]


def _extract_docstring(node: tree_sitter.Node, src_bytes: bytes) -> str:
    body = node.child_by_field_name("body")
    if body and body.children:
        first_stmt = body.children[0]
        if first_stmt.type == "expression_statement" and first_stmt.children:
            inner = first_stmt.children[0]
            if inner.type == "string":
                raw = _node_text(inner, src_bytes).strip("\"' \n\r\t")
                return raw.splitlines()[0].strip()[:160] if raw else ""
    return ""


def _extract_bases(node: tree_sitter.Node, src_bytes: bytes) -> list[str]:
    bases: list[str] = []
    for field_name in ("superclasses", "superclass", "interfaces"):
        sub = node.child_by_field_name(field_name)
        if sub is not None:
            for ident in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", _node_text(sub, src_bytes)):
                if ident not in {"extends", "implements", "object"}:
                    bases.append(ident)
    for child in node.children:
        if child.type in {"argument_list", "class_heritage", "superclass"} and node.type.startswith("class"):
            for ident in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", _node_text(child, src_bytes)):
                if ident not in {"extends", "implements", "object"} and ident not in bases:
                    bases.append(ident)
    return bases


def _extract_callee_name(call_node: tree_sitter.Node, src_bytes: bytes) -> str:
    fn_node = call_node.child_by_field_name("function") or (
        call_node.children[0] if call_node.children else None
    )
    if fn_node is None:
        return ""
    raw = _node_text(fn_node, src_bytes).strip()
    if "." in raw:
        return raw.rsplit(".", 1)[-1].strip()
    if "::" in raw:
        return raw.rsplit("::", 1)[-1].strip()
    return raw


def _parse_with_treesitter(
    rel_path: str,
    lang_name: str,
    ts_lang: tree_sitter.Language,
    content: str,
) -> ParsedFileResult:
    src_bytes = content.encode("utf-8", errors="replace")
    lines = content.splitlines()
    parser = tree_sitter.Parser(ts_lang)
    tree = parser.parse(src_bytes)

    symbols: list[ExtractedSymbol] = []
    imports: list[str] = []
    file_calls: list[str] = []
    err_lines: list[int] = []

    def walk(node: tree_sitter.Node, scope_stack: list[str], current_sym: ExtractedSymbol | None) -> None:
        if node.type == "ERROR" or node.is_missing:
            err_lines.append(node.start_point[0] + 1)

        if node.type in IMPORT_NODE_TYPES:
            imp_txt = _node_text(node, src_bytes)
            imports.extend(_parse_import_targets(imp_txt))

        sym_kind = DEFINITION_NODE_TYPES.get(node.type)
        next_sym = current_sym
        pushed_scope = False

        # Handle JS/TS `const foo = () => {}` arrow functions
        if sym_kind is None and node.type == "variable_declarator":
            val_node = node.child_by_field_name("value")
            if val_node is not None and val_node.type in {"arrow_function", "function_expression"}:
                sym_kind = "function"

        if sym_kind is not None:
            name = _extract_identifier_name(node, src_bytes)
            if name:
                qualname = ".".join([*scope_stack, name]) if scope_stack else name
                kind = "method" if (sym_kind == "function" and scope_stack) else sym_kind
                extracted = ExtractedSymbol(
                    name=name,
                    qualname=qualname,
                    kind=kind,
                    file=rel_path,
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    signature=_extract_signature_line(node, lines),
                    docstring=_extract_docstring(node, src_bytes),
                    bases=_extract_bases(node, src_bytes) if kind == "class" else [],
                )
                symbols.append(extracted)
                next_sym = extracted
                if kind in {"class", "interface"}:
                    scope_stack.append(name)
                    pushed_scope = True

        if node.type in CALL_NODE_TYPES:
            callee = _extract_callee_name(node, src_bytes)
            if callee and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", callee):
                if current_sym is not None:
                    if callee not in current_sym.calls:
                        current_sym.calls.append(callee)
                elif callee not in file_calls:
                    file_calls.append(callee)

        for child in node.children:
            walk(child, scope_stack, next_sym)

        if pushed_scope:
            scope_stack.pop()

    walk(tree.root_node, [], None)
    return ParsedFileResult(
        file=rel_path,
        language=lang_name,
        tier="tree-sitter",
        symbols=symbols,
        imports=list(dict.fromkeys(imports)),
        file_calls=file_calls,
        has_syntax_error=tree.root_node.has_error,
        syntax_error_lines=sorted(set(err_lines)),
    )


def _parse_import_targets(import_stmt: str) -> list[str]:
    targets: list[str] = []
    # Python: from a.b import c / import a.b
    m_from = re.search(r"\bfrom\s+([A-Za-z0-9_\.]+)\s+import\b", import_stmt)
    if m_from:
        targets.append(m_from.group(1))
        return targets
    m_py_imp = re.match(r"^\s*import\s+([A-Za-z0-9_,\s\.]+)$", import_stmt.strip())
    if m_py_imp and not ("{" in import_stmt or '"' in import_stmt or "'" in import_stmt):
        for part in m_py_imp.group(1).split(","):
            tok = part.strip().split(" as ")[0].strip()
            if tok:
                targets.append(tok)
        return targets
    # JS/TS/Go/Rust string literals: import ... from "./foo" / import "pkg/bar"
    for quoted in re.findall(r"['\"]([^'\"]+)['\"]", import_stmt):
        targets.append(quoted)
    # Rust `use crate::foo::bar;`
    m_use = re.search(r"\buse\s+([A-Za-z0-9_:]+)", import_stmt)
    if m_use:
        targets.append(m_use.group(1))
    return targets


FALLBACK_DEF_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("class", re.compile(r"^\s*(?:export\s+)?(?:abstract\s+)?(?:class|struct|interface|trait|module)\s+([A-Za-z_][A-Za-z0-9_]*)")),
    ("function", re.compile(r"^\s*(?:pub\s+)?(?:export\s+)?(?:async\s+)?(?:def|fn|func|function|sub|proc)\s+([A-Za-z_][A-Za-z0-9_]*)")),
    ("type", re.compile(r"^\s*(?:CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|VIEW|FUNCTION))\s+([A-Za-z_][A-Za-z0-9_\.]*)", re.IGNORECASE)),
]

FALLBACK_IMPORT_RE = re.compile(
    r"^\s*(?:import|from|require|include|use|#include)\s+['\"<]?([A-Za-z0-9_./\-]+)"
)
FALLBACK_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
KEYWORDS_TO_IGNORE = {
    "if",
    "for",
    "while",
    "switch",
    "catch",
    "return",
    "sizeof",
    "typeof",
    "def",
    "fn",
    "func",
    "function",
    "class",
}


def _parse_with_fallback(rel_path: str, lang_label: str, content: str) -> ParsedFileResult:
    """Tier 3 language-agnostic heuristic parser for unsupported languages and DSLs."""
    lines = content.splitlines()
    symbols: list[ExtractedSymbol] = []
    imports: list[str] = []
    calls: list[str] = []

    for idx, line in enumerate(lines, start=1):
        imp_match = FALLBACK_IMPORT_RE.match(line)
        if imp_match:
            imports.append(imp_match.group(1))

        matched_def = False
        for kind, pat in FALLBACK_DEF_PATTERNS:
            m = pat.match(line)
            if m:
                name = m.group(1)
                symbols.append(
                    ExtractedSymbol(
                        name=name,
                        qualname=name,
                        kind=kind,
                        file=rel_path,
                        start_line=idx,
                        end_line=min(len(lines), idx + 10),
                        signature=line.strip()[:200],
                    )
                )
                matched_def = True
                break

        if not matched_def:
            for call_m in FALLBACK_CALL_RE.finditer(line):
                cname = call_m.group(1)
                if cname.lower() not in KEYWORDS_TO_IGNORE and cname not in calls:
                    calls.append(cname)

    if symbols and calls:
        # Attach calls conservatively to file-level or symbols inside range
        for sym in symbols:
            sym.calls = calls[:20]

    return ParsedFileResult(
        file=rel_path,
        language=lang_label,
        tier="fallback",
        symbols=symbols,
        imports=list(dict.fromkeys(imports)),
        file_calls=calls[:30],
    )


@dataclass(slots=True)
class ScipDocumentData:
    relative_path: str
    definitions: list[tuple[str, int]] = field(default_factory=list)  # (symbol_id, line_1based)
    references: list[tuple[str, int]] = field(default_factory=list)  # (symbol_id, line_1based)


def load_scip_index(scip_path: Path) -> list[ScipDocumentData]:
    """Tier 1 loader: parse SCIP JSON or binary protobuf wire format (zero external codegen required)."""
    if not scip_path.is_file():
        return []
    raw = scip_path.read_bytes()
    if not raw:
        return []

    # Support JSON-serialized SCIP index first (e.g. `scip print --json` or test fixtures)
    stripped = raw.lstrip()
    if stripped.startswith(b"{"):
        try:
            data = json.loads(raw.decode("utf-8"))
            return _parse_scip_json(data)
        except Exception:
            return []

    # Parse binary protobuf SCIP Index message (field 3 = repeated Document)
    try:
        return _parse_scip_protobuf(raw)
    except Exception:
        return []


def _parse_scip_json(data: dict[str, Any]) -> list[ScipDocumentData]:
    docs: list[ScipDocumentData] = []
    for doc in data.get("documents", []):
        rel_path = str(doc.get("relative_path", "")).replace("\\", "/")
        if not rel_path:
            continue
        item = ScipDocumentData(relative_path=rel_path)
        for occ in doc.get("occurrences", []):
            sym = str(occ.get("symbol", ""))
            if not sym or sym.startswith("local "):
                continue
            rng = occ.get("range", [0])
            line = int(rng[0]) + 1 if rng else 1
            roles = int(occ.get("symbol_roles", 0))
            if roles & 0x1:  # Definition bit in SCIP SymbolRole
                item.definitions.append((sym, line))
            else:
                item.references.append((sym, line))
        docs.append(item)
    return docs


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
    return result, pos


def _iter_proto_fields(buf: bytes) -> list[tuple[int, int, int | bytes]]:
    fields: list[tuple[int, int, int | bytes]] = []
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            fields.append((field_num, wire_type, val))
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            chunk = buf[pos : pos + length]
            pos += length
            fields.append((field_num, wire_type, chunk))
        elif wire_type == 1:
            pos += 8
        elif wire_type == 5:
            pos += 4
        else:
            break
    return fields


def _parse_scip_protobuf(raw: bytes) -> list[ScipDocumentData]:
    """Minimal wire-level parser for sourcegraph/scip.proto Index -> Document -> Occurrence."""
    docs: list[ScipDocumentData] = []
    for field_num, wire_type, payload in _iter_proto_fields(raw):
        # Index.documents is field 3 (length-delimited)
        if field_num == 3 and wire_type == 2 and isinstance(payload, bytes):
            rel_path = ""
            occ_blobs: list[bytes] = []
            for d_num, d_wire, d_val in _iter_proto_fields(payload):
                if d_num == 1 and d_wire == 2 and isinstance(d_val, bytes):
                    # Note: in scip.proto, field 4 is language, field 1 is relative_path (or vice versa in older drafts; check '/' or '.')
                    candidate = d_val.decode("utf-8", errors="ignore")
                    if "/" in candidate or "." in candidate:
                        rel_path = candidate.replace("\\", "/")
                elif d_num == 2 and d_wire == 2 and isinstance(d_val, bytes):
                    occ_blobs.append(d_val)
            if not rel_path:
                continue
            doc_item = ScipDocumentData(relative_path=rel_path)
            for occ_bytes in occ_blobs:
                rng_vals: list[int] = []
                sym_str = ""
                roles = 0
                for o_num, o_wire, o_val in _iter_proto_fields(occ_bytes):
                    if o_num == 1 and o_wire == 2 and isinstance(o_val, bytes):
                        p = 0
                        while p < len(o_val):
                            v, p = _read_varint(o_val, p)
                            rng_vals.append(v)
                    elif o_num == 1 and o_wire == 0 and isinstance(o_val, int):
                        rng_vals.append(o_val)
                    elif o_num == 2 and o_wire == 2 and isinstance(o_val, bytes):
                        sym_str = o_val.decode("utf-8", errors="ignore")
                    elif o_num == 3 and o_wire == 0 and isinstance(o_val, int):
                        roles = o_val
                if sym_str and not sym_str.startswith("local "):
                    line = (rng_vals[0] + 1) if rng_vals else 1
                    if roles & 0x1:
                        doc_item.definitions.append((sym_str, line))
                    else:
                        doc_item.references.append((sym_str, line))
            docs.append(doc_item)
    return docs
