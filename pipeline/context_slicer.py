"""Dependency-aware AST context slicing for T5APR using Tree-sitter.

Extracts a compact, dependency-preserving slice around a buggy line when a
function exceeds `max_tokens` (leaving small functions untouched).
"""

from __future__ import annotations

from typing import Optional

import tree_sitter
import tree_sitter_java
import tree_sitter_python

_PY_LANGUAGE = tree_sitter.Language(tree_sitter_python.language())
_JAVA_LANGUAGE = tree_sitter.Language(tree_sitter_java.language())

_FUNC_TYPES = {
    "Python": {"function_definition"},
    "Java": {"method_declaration", "constructor_declaration"},
}

_CONTROL_FLOW_TYPES = {
    "Python": {
        "if_statement",
        "elif_clause",
        "else_clause",
        "for_statement",
        "while_statement",
        "try_statement",
        "except_clause",
        "finally_clause",
        "with_statement",
    },
    "Java": {
        "if_statement",
        "for_statement",
        "enhanced_for_statement",
        "while_statement",
        "do_statement",
        "try_statement",
        "catch_clause",
        "finally_clause",
        "switch_statement",
    },
}


def _get_parser(language: str) -> Optional[tree_sitter.Parser]:
    if language == "Python":
        return tree_sitter.Parser(_PY_LANGUAGE)
    if language == "Java":
        return tree_sitter.Parser(_JAVA_LANGUAGE)
    return None


def _count_tokens(code: str, tokenizer=None) -> int:
    normalized = " ".join(code.split())
    if not normalized:
        return 0
    if tokenizer is not None:
        return len(tokenizer.encode(normalized, truncation=False, add_special_tokens=False))
    return len(normalized.split())


def _exceeds_token_limit(code: str, max_tokens: int, tokenizer=None) -> bool:
    return _count_tokens(code, tokenizer=tokenizer) > max_tokens


def _iter_nodes(node: tree_sitter.Node):
    """Iterative pre-order AST traversal (avoids Python recursion limits on deep expressions)."""
    stack = [node]
    while stack:
        curr = stack.pop()
        yield curr
        if curr.children:
            stack.extend(reversed(curr.children))


def _node_text(node: tree_sitter.Node, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _find_enclosing_function(
    root: tree_sitter.Node, target_row: int, func_types: set[str]
) -> tree_sitter.Node:
    best = root
    for node in _iter_nodes(root):
        if node.type in func_types and node.start_point[0] <= target_row <= node.end_point[0]:
            if (node.end_byte - node.start_byte) <= (best.end_byte - best.start_byte):
                best = node
    return best


def _find_target_node(func_node: tree_sitter.Node, target_row: int) -> tree_sitter.Node:
    best = func_node
    for node in _iter_nodes(func_node):
        if node.start_point[0] <= target_row <= node.end_point[0]:
            if (node.end_byte - node.start_byte) <= (best.end_byte - best.start_byte):
                best = node
    return best


def _collect_identifiers_on_row(
    func_node: tree_sitter.Node, target_row: int, source_bytes: bytes
) -> set[str]:
    names: set[str] = set()
    for node in _iter_nodes(func_node):
        if node.type == "identifier" and node.start_point[0] <= target_row <= node.end_point[0]:
            names.add(_node_text(node, source_bytes))
    return names


def _collect_lhs_identifiers(node: tree_sitter.Node, source_bytes: bytes) -> set[str]:
    """Extract identifiers being defined or assigned on the left-hand side of a statement."""
    lhs: set[str] = set()
    if node.type in {"assignment", "augmented_assignment"}:
        left = node.child_by_field_name("left")
        if left is not None:
            for sub in _iter_nodes(left):
                if sub.type == "identifier":
                    lhs.add(_node_text(sub, source_bytes))
    elif node.type == "assignment_expression":
        left = node.child_by_field_name("left")
        if left is not None:
            for sub in _iter_nodes(left):
                if sub.type == "identifier":
                    lhs.add(_node_text(sub, source_bytes))
    elif node.type == "local_variable_declaration":
        for sub in _iter_nodes(node):
            if sub.type == "variable_declarator":
                name_node = sub.child_by_field_name("name")
                if name_node is not None:
                    lhs.add(_node_text(name_node, source_bytes))
    elif node.type == "update_expression":
        for sub in _iter_nodes(node):
            if sub.type == "identifier":
                lhs.add(_node_text(sub, source_bytes))
    elif node.type in {"for_statement", "enhanced_for_statement"}:
        for field in ("left", "name"):
            target = node.child_by_field_name(field)
            if target is not None:
                for sub in _iter_nodes(target):
                    if sub.type == "identifier":
                        lhs.add(_node_text(sub, source_bytes))
    return lhs


def slice_context(
    full_code: str,
    buggy_line_number: int,
    language: str,
    max_tokens: int = 450,
    tokenizer=None,
) -> str:
    """Return a dependency-aware AST slice around `buggy_line_number` if code exceeds `max_tokens`."""
    if not full_code.strip():
        return full_code

    if not _exceeds_token_limit(full_code, max_tokens=max_tokens, tokenizer=tokenizer):
        return full_code

    parser = _get_parser(language)
    if parser is None:
        return full_code

    lines = full_code.splitlines()
    if not (1 <= buggy_line_number <= len(lines)):
        return full_code

    target_row = buggy_line_number - 1
    source_bytes = full_code.encode("utf-8")
    tree = parser.parse(source_bytes)

    func_types = _FUNC_TYPES.get(language, set())
    cf_types = _CONTROL_FLOW_TYPES.get(language, set())

    func_node = _find_enclosing_function(tree.root_node, target_row, func_types)
    target_node = _find_target_node(func_node, target_row)
    referenced_ids = _collect_identifiers_on_row(func_node, target_row, source_bytes)

    kept_rows: set[int] = {target_row}

    # (a) Enclosing function/method signature
    if func_node.type in func_types:
        body_node = func_node.child_by_field_name("body")
        sig_end = func_node.start_point[0]
        if body_node is not None:
            for child in func_node.children:
                if child == body_node:
                    break
                sig_end = max(sig_end, child.end_point[0])
        for r in range(func_node.start_point[0], sig_end + 1):
            kept_rows.add(r)

    # (b) Declarations/assignments inside the function before the buggy line
    def_node_types = {
        "assignment",
        "augmented_assignment",
        "assignment_expression",
        "local_variable_declaration",
        "update_expression",
        "for_statement",
        "enhanced_for_statement",
    }
    if referenced_ids:
        for node in _iter_nodes(func_node):
            if node.start_point[0] >= target_row:
                continue
            if node.type in def_node_types:
                lhs_ids = _collect_lhs_identifiers(node, source_bytes)
                if lhs_ids & referenced_ids:
                    if node.type in {"for_statement", "enhanced_for_statement"}:
                        kept_rows.add(node.start_point[0])
                    else:
                        for r in range(node.start_point[0], node.end_point[0] + 1):
                            kept_rows.add(r)

    # (c) Enclosing control-flow headers
    curr: Optional[tree_sitter.Node] = target_node
    while curr is not None and curr != func_node:
        if curr.type in cf_types:
            kept_rows.add(curr.start_point[0])
        curr = curr.parent

    # (d) Expand outward symmetrically (-1, +1, -2, +2, ...) inside the enclosing
    #     function (then full_code if needed) until reaching max_tokens.
    def _current_tokens(rows: set[int]) -> int:
        snippet = "\n".join(lines[r] for r in sorted(rows) if 0 <= r < len(lines))
        return _count_tokens(snippet, tokenizer=tokenizer)

    func_start = func_node.start_point[0] if func_node.type in func_types else 0
    func_end = func_node.end_point[0] if func_node.type in func_types else len(lines) - 1

    tok_count = _current_tokens(kept_rows)
    max_dist = max(target_row - func_start, func_end - target_row)
    for dist in range(1, max_dist + 1):
        for cand_row in (target_row - dist, target_row + dist):
            if func_start <= cand_row <= func_end and cand_row not in kept_rows:
                if not lines[cand_row].strip():
                    continue
                next_rows = kept_rows | {cand_row}
                next_toks = _current_tokens(next_rows)
                if next_toks <= max_tokens:
                    kept_rows = next_rows
                    tok_count = next_toks
        if tok_count >= max_tokens - 5:
            break

    # If enclosing method was smaller than max_tokens, expand outward in full_code too
    if tok_count < max_tokens - 5:
        full_max_dist = max(target_row, len(lines) - 1 - target_row)
        for dist in range(1, full_max_dist + 1):
            for cand_row in (target_row - dist, target_row + dist):
                if 0 <= cand_row < len(lines) and cand_row not in kept_rows:
                    if not lines[cand_row].strip():
                        continue
                    next_rows = kept_rows | {cand_row}
                    next_toks = _current_tokens(next_rows)
                    if next_toks <= max_tokens:
                        kept_rows = next_rows
                        tok_count = next_toks
            if tok_count >= max_tokens - 5:
                break

    # (e) Preserve original line order
    sliced_lines = [lines[r] for r in sorted(kept_rows) if 0 <= r < len(lines)]
    return "\n".join(sliced_lines)
