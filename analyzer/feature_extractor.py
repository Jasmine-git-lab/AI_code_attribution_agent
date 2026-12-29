"""Feature extraction across structural, documentation, naming, complexity, and statistical dimensions.

IMPORTANT: Extracted features are measurable indicators of coding style and structure.
They are NOT proof of AI or human authorship.
"""

from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from analyzer.code_parser import FunctionInfo, ParsedFile
from utils.helpers import (
    IDIOMATIC_SHORT_NAMES,
    STRUCTURED_DOC_RE,
    TODO_FIXME_RE,
    classify_identifier_style,
    coefficient_of_variation,
    safe_div,
    shannon_entropy,
)

# Optional radon integration (falls back to AST-based McCabe complexity).
try:
    from radon.complexity import cc_visit as _radon_cc_visit
    from radon.metrics import mi_visit as _radon_mi_visit

    HAS_RADON = True
except Exception:
    _radon_cc_visit = None
    _radon_mi_visit = None
    HAS_RADON = False


@dataclass
class FunctionFeatures:
    """Measurable feature vector for a single function or method."""

    qualified_name: str
    lineno: int
    end_lineno: int
    length: int
    is_method: bool
    is_async: bool
    num_args: int
    annotated_args: int
    annotation_ratio: float
    has_return_annotation: bool
    has_docstring: bool
    docstring_words: int
    num_loops: int
    num_conditionals: int
    num_returns: int
    num_try_except: int
    num_comprehensions: int
    max_nesting_depth: int
    cyclomatic_complexity: int
    naming_style: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "qualified_name": self.qualified_name,
            "lineno": self.lineno,
            "end_lineno": self.end_lineno,
            "length": self.length,
            "is_method": self.is_method,
            "is_async": self.is_async,
            "num_args": self.num_args,
            "annotated_args": self.annotated_args,
            "annotation_ratio": round(self.annotation_ratio, 3),
            "has_return_annotation": self.has_return_annotation,
            "has_docstring": self.has_docstring,
            "docstring_words": self.docstring_words,
            "num_loops": self.num_loops,
            "num_conditionals": self.num_conditionals,
            "num_returns": self.num_returns,
            "num_try_except": self.num_try_except,
            "num_comprehensions": self.num_comprehensions,
            "max_nesting_depth": self.max_nesting_depth,
            "cyclomatic_complexity": self.cyclomatic_complexity,
            "naming_style": self.naming_style,
        }


@dataclass
class FileFeatures:
    """Categorized measurable features extracted from a parsed Python file."""

    relative_path: str
    file_name: str
    structural: dict[str, Any] = field(default_factory=dict)
    documentation: dict[str, Any] = field(default_factory=dict)
    naming_formatting: dict[str, Any] = field(default_factory=dict)
    complexity: dict[str, Any] = field(default_factory=dict)
    statistical: dict[str, Any] = field(default_factory=dict)
    function_features: list[FunctionFeatures] = field(default_factory=list)
    feature_note: str = (
        "All extracted features are observable style/structural signals, "
        "not definitive evidence of AI or human authorship."
    )

    def to_flat_dict(self) -> dict[str, Any]:
        """Flatten numeric/scalar features into a single dict (for ML/CSV readiness)."""
        flat: dict[str, Any] = {
            "relative_path": self.relative_path,
            "file_name": self.file_name,
        }
        for section in (
            self.structural,
            self.documentation,
            self.naming_formatting,
            self.complexity,
            self.statistical,
        ):
            for key, value in section.items():
                if not isinstance(value, (list, dict)):
                    flat[key] = value
        return flat

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "file_name": self.file_name,
            "structural": self.structural,
            "documentation": self.documentation,
            "naming_formatting": self.naming_formatting,
            "complexity": self.complexity,
            "statistical": self.statistical,
            "functions": [fn.to_dict() for fn in self.function_features],
            "feature_note": self.feature_note,
        }


def _compute_naming_consistency(names: list[str], preferred_style: str) -> tuple[float, str]:
    """Compute dominant naming style and proportion of names conforming to it."""
    filtered = [n for n in names if not (n.startswith("__") and n.endswith("__"))]
    if not filtered:
        return 1.0, preferred_style

    styles = [classify_identifier_style(n) for n in filtered]
    counts = Counter(styles)
    dominant_style, dominant_count = counts.most_common(1)[0]
    consistency = safe_div(dominant_count, len(filtered), 1.0)
    return round(consistency, 3), dominant_style


def _compute_formatting_metrics(parsed: ParsedFile) -> dict[str, Any]:
    """Measure indentation consistency, line lengths, whitespace, and quote consistency."""
    lines = parsed.lines
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return {
            "formatting_consistency": 1.0,
            "indent_consistency": 1.0,
            "dominant_indent_step": 4,
            "trailing_whitespace_ratio": 0.0,
            "max_line_length": 0,
            "avg_line_length": 0.0,
            "lines_over_79_ratio": 0.0,
            "lines_over_100_ratio": 0.0,
            "quote_style_consistency": 1.0,
            "dominant_quote_style": "none",
            "blank_line_ratio": 0.0,
        }

    # Trailing whitespace
    trailing_ws = sum(1 for ln in lines if ln != ln.rstrip(" \t"))
    trailing_ratio = safe_div(trailing_ws, len(lines), 0.0)

    # Line lengths
    lengths = [len(ln) for ln in non_empty]
    max_len = max(lengths)
    avg_len = sum(lengths) / len(lengths)
    over_79 = safe_div(sum(1 for l in lengths if l > 79), len(lengths))
    over_100 = safe_div(sum(1 for l in lengths if l > 100), len(lengths))

    # Indentation step analysis (spaces vs tabs)
    tab_indented = sum(1 for ln in non_empty if ln.startswith("\t"))
    space_indented_widths: list[int] = []
    for ln in non_empty:
        if ln.startswith(" "):
            width = len(ln) - len(ln.lstrip(" "))
            if width > 0:
                space_indented_widths.append(width)

    if space_indented_widths:
        mult4 = sum(1 for w in space_indented_widths if w % 4 == 0)
        mult2 = sum(1 for w in space_indented_widths if w % 2 == 0 and w % 4 != 0)
        if mult4 >= mult2:
            dominant_step = 4
            indent_consistency = safe_div(mult4, len(space_indented_widths) + tab_indented)
        else:
            dominant_step = 2
            indent_consistency = safe_div(mult2, len(space_indented_widths) + tab_indented)
    elif tab_indented:
        dominant_step = 0  # tabs
        indent_consistency = 1.0
    else:
        dominant_step = 4
        indent_consistency = 1.0

    # Quote style consistency
    quotes = parsed.string_quote_styles
    if quotes:
        q_counts = Counter(quotes)
        dom_q, dom_q_count = q_counts.most_common(1)[0]
        quote_consistency = safe_div(dom_q_count, len(quotes))
    else:
        dom_q = "none"
        quote_consistency = 1.0

    blank_ratio = safe_div(parsed.blank_lines, len(lines), 0.0)

    # Composite formatting consistency score (0-1)
    score = (
        0.45 * indent_consistency
        + 0.25 * (1.0 - min(1.0, trailing_ratio * 5.0))
        + 0.15 * (1.0 - over_100)
        + 0.15 * quote_consistency
    )

    return {
        "formatting_consistency": round(score, 3),
        "indent_consistency": round(indent_consistency, 3),
        "dominant_indent_step": dominant_step,
        "trailing_whitespace_ratio": round(trailing_ratio, 4),
        "max_line_length": max_len,
        "avg_line_length": round(avg_len, 2),
        "lines_over_79_ratio": round(over_79, 3),
        "lines_over_100_ratio": round(over_100, 3),
        "quote_style_consistency": round(quote_consistency, 3),
        "dominant_quote_style": dom_q,
        "blank_line_ratio": round(blank_ratio, 3),
    }


def _compute_repetition_metrics(lines: list[str]) -> tuple[float, int]:
    """Compute fraction of repeated non-trivial normalized source lines."""
    normalized: list[str] = []
    trivial = {
        "pass",
        "return",
        "break",
        "continue",
        "else:",
        "try:",
        "finally:",
        "}",
        "]",
        ")",
        "return none",
        "return true",
        "return false",
    }
    for ln in lines:
        s = " ".join(ln.strip().split())
        if not s or s.startswith("#") or len(s) < 10:
            continue
        if s.lower() in trivial:
            continue
        if s.startswith("import ") or s.startswith("from "):
            continue
        normalized.append(s)

    if len(normalized) < 4:
        return 0.0, 0

    counts = Counter(normalized)
    duplicate_occurrences = sum(c - 1 for c in counts.values() if c >= 2)
    ratio = safe_div(duplicate_occurrences, len(normalized), 0.0)
    return round(ratio, 3), duplicate_occurrences


def _ast_ngram_set(node_types: list[str], n: int = 3) -> set[tuple[str, ...]]:
    """Build a set of AST node-type n-grams for structural similarity comparison."""
    if len(node_types) < n:
        return {tuple(node_types)} if node_types else set()
    return {tuple(node_types[i : i + n]) for i in range(len(node_types) - n + 1)}


def _compute_structural_similarity(functions: list[FunctionInfo]) -> tuple[float, float, list[dict[str, Any]]]:
    """Compute pairwise AST structural Jaccard similarity between functions in a file.

    Limits comparisons to keep performance fast on large files.
    """
    eligible = [f for f in functions if len(f.ast_node_types) >= 8]
    if len(eligible) < 2:
        return 0.0, 0.0, []

    # Cap at 40 functions to avoid O(n^2) slowdowns in huge modules
    eligible = eligible[:40]
    gram_sets = [_ast_ngram_set(f.ast_node_types, n=3) for f in eligible]

    sims: list[float] = []
    similar_pairs: list[dict[str, Any]] = []
    for i in range(len(eligible)):
        for j in range(i + 1, len(eligible)):
            a, b = gram_sets[i], gram_sets[j]
            if not a or not b:
                continue
            union_size = len(a | b)
            if union_size == 0:
                continue
            jaccard = len(a & b) / union_size
            sims.append(jaccard)
            if jaccard >= 0.65:
                similar_pairs.append(
                    {
                        "func_a": eligible[i].qualified_name,
                        "func_b": eligible[j].qualified_name,
                        "similarity": round(jaccard, 3),
                    }
                )

    if not sims:
        return 0.0, 0.0, []

    similar_pairs.sort(key=lambda item: item["similarity"], reverse=True)
    return round(sum(sims) / len(sims), 3), round(max(sims), 3), similar_pairs[:10]


def _compute_complexity_with_radon(parsed: ParsedFile) -> tuple[float, float, float, float | None, str]:
    """Compute cyclomatic complexity (and MI) using radon if available, else AST fallback."""
    if HAS_RADON and parsed.ast_parsed and parsed.source_code:
        try:
            blocks = _radon_cc_visit(parsed.source_code)
            mi_score = None
            try:
                mi_val = _radon_mi_visit(parsed.source_code, multi=True)
                mi_score = round(float(mi_val), 2)
            except Exception:
                mi_score = None

            if blocks:
                vals = [float(b.complexity) for b in blocks]
                return (
                    round(sum(vals), 2),
                    round(sum(vals) / len(vals), 2),
                    round(max(vals), 2),
                    mi_score,
                    "radon",
                )
            return 1.0, 1.0, 1.0, mi_score, "radon"
        except Exception:
            pass

    # Fallback: AST-based McCabe complexity from parsed functions
    if parsed.functions:
        vals = [float(f.cyclomatic_complexity) for f in parsed.functions]
        return (
            round(sum(vals), 2),
            round(sum(vals) / len(vals), 2),
            round(max(vals), 2),
            None,
            "ast_mccabe",
        )

    baseline = 1.0 + parsed.num_loops + parsed.num_conditionals + parsed.num_try_except
    return round(baseline, 2), round(baseline, 2), round(baseline, 2), None, "ast_mccabe"


def _extract_function_features(parsed: ParsedFile) -> list[FunctionFeatures]:
    results: list[FunctionFeatures] = []
    for fn in parsed.functions:
        ann_ratio = safe_div(fn.annotated_args, fn.num_args, 1.0 if fn.has_return_annotation else 0.0)
        results.append(
            FunctionFeatures(
                qualified_name=fn.qualified_name,
                lineno=fn.lineno,
                end_lineno=fn.end_lineno,
                length=fn.length,
                is_method=fn.is_method,
                is_async=fn.is_async,
                num_args=fn.num_args,
                annotated_args=fn.annotated_args,
                annotation_ratio=ann_ratio,
                has_return_annotation=fn.has_return_annotation,
                has_docstring=fn.has_docstring,
                docstring_words=fn.docstring_words,
                num_loops=fn.num_loops,
                num_conditionals=fn.num_conditionals,
                num_returns=fn.num_returns,
                num_try_except=fn.num_try_except,
                num_comprehensions=fn.num_comprehensions,
                max_nesting_depth=fn.max_nesting_depth,
                cyclomatic_complexity=fn.cyclomatic_complexity,
                naming_style=classify_identifier_style(fn.name),
            )
        )
    return results


def extract_file_features(parsed: ParsedFile) -> FileFeatures:
    """Extract all 5 feature categories (A–E) for a parsed Python file."""
    ff = FileFeatures(relative_path=parsed.relative_path, file_name=parsed.file_name)

    funcs = parsed.functions
    classes = parsed.classes
    func_lengths = [float(f.length) for f in funcs]

    # ---- A. Structural features ----
    num_annotated_funcs = sum(
        1 for f in funcs if f.has_return_annotation or f.annotated_args > 0
    )
    ff.structural = {
        "total_lines": parsed.total_lines,
        "code_lines": parsed.code_lines,
        "blank_lines": parsed.blank_lines,
        "num_functions": len(funcs),
        "num_async_functions": sum(1 for f in funcs if f.is_async),
        "num_methods": sum(1 for f in funcs if f.is_method),
        "num_classes": len(classes),
        "avg_function_length": round(sum(func_lengths) / len(func_lengths), 2) if func_lengths else 0.0,
        "max_function_length": int(max(func_lengths)) if func_lengths else 0,
        "min_function_length": int(min(func_lengths)) if func_lengths else 0,
        "std_function_length": round(statistics.pstdev(func_lengths), 2) if len(func_lengths) >= 2 else 0.0,
        "num_loops": parsed.num_loops,
        "num_conditionals": parsed.num_conditionals,
        "max_nesting_depth": parsed.max_nesting_depth,
        "avg_nesting_depth": (
            round(sum(f.max_nesting_depth for f in funcs) / len(funcs), 2) if funcs else float(parsed.max_nesting_depth)
        ),
        "num_imports": parsed.num_import_statements,
        "num_imported_names": len(parsed.imports),
        "num_return_statements": parsed.num_returns,
        "num_try_except": parsed.num_try_except,
        "num_comprehensions": parsed.num_comprehensions,
        "num_lambdas": parsed.num_lambdas,
        "num_assertions": parsed.num_assertions,
        "num_raises": parsed.num_raises,
        "num_with_blocks": parsed.num_with_blocks,
        "num_annotated_assigns": parsed.num_annotated_assigns,
        "num_type_annotated_functions": num_annotated_funcs,
        "type_annotation_ratio": round(safe_div(num_annotated_funcs, len(funcs), 0.0), 3),
    }

    # ---- B. Documentation features ----
    all_docs: list[str] = []
    if parsed.module_docstring.strip():
        all_docs.append(parsed.module_docstring)
    def_docs = [f.docstring for f in funcs if f.has_docstring] + [c.docstring for c in classes if c.has_docstring]
    all_docs.extend(def_docs)

    doc_targets_total = len(funcs) + len(classes)
    doc_targets_present = sum(1 for f in funcs if f.has_docstring) + sum(1 for c in classes if c.has_docstring)
    docstring_frequency = safe_div(doc_targets_present, doc_targets_total, 1.0 if parsed.module_docstring else 0.0)

    structured_docs = sum(1 for d in (def_docs or all_docs) if STRUCTURED_DOC_RE.search(d))
    structured_doc_ratio = safe_div(structured_docs, len(def_docs or all_docs), 0.0)
    avg_doc_words = safe_div(sum(len(d.split()) for d in all_docs), len(all_docs), 0.0)
    avg_doc_chars = safe_div(sum(len(d) for d in all_docs), len(all_docs), 0.0)

    # Documentation consistency: how uniformly documented definitions are (not just "high docstrings").
    # High when either almost all or almost none are consistently styled, adjusted for structured style uniformity.
    if doc_targets_total >= 2:
        presence_uniformity = max(docstring_frequency, 1.0 - docstring_frequency)
        if doc_targets_present > 0:
            style_uniformity = max(structured_doc_ratio, 1.0 - structured_doc_ratio)
            doc_consistency = 0.55 * presence_uniformity + 0.45 * style_uniformity
        else:
            doc_consistency = 0.0
    elif doc_targets_total == 1:
        doc_consistency = 1.0 if doc_targets_present == 1 else 0.0
    else:
        doc_consistency = 1.0 if parsed.module_docstring else 0.0

    comment_texts = [c.text for c in parsed.comments]
    todo_fixme_count = sum(1 for txt in comment_texts if TODO_FIXME_RE.search(txt))
    avg_comment_words = safe_div(sum(len(txt.split()) for txt in comment_texts), len(comment_texts), 0.0)
    explanatory_comments = sum(1 for txt in comment_texts if len(txt.split()) >= 5 and not TODO_FIXME_RE.search(txt))
    comment_total_count = parsed.comment_only_lines + parsed.inline_comment_lines
    comment_to_code_ratio = safe_div(comment_total_count, parsed.code_lines, 0.0)

    ff.documentation = {
        "has_module_docstring": bool(parsed.module_docstring.strip()),
        "docstring_count": len(all_docs),
        "docstring_lines": parsed.docstring_lines,
        "docstring_frequency": round(docstring_frequency, 3),
        "avg_docstring_length_words": round(avg_doc_words, 2),
        "avg_docstring_length_chars": round(avg_doc_chars, 2),
        "structured_docstring_count": structured_docs,
        "structured_docstring_ratio": round(structured_doc_ratio, 3),
        "documentation_consistency": round(doc_consistency, 3),
        "comment_line_count": parsed.comment_only_lines,
        "inline_comment_count": parsed.inline_comment_lines,
        "total_comment_count": comment_total_count,
        "comment_to_code_ratio": round(comment_to_code_ratio, 3),
        "avg_comment_length_words": round(avg_comment_words, 2),
        "explanatory_comment_ratio": round(safe_div(explanatory_comments, len(comment_texts), 0.0), 3),
        "todo_fixme_count": todo_fixme_count,
    }

    # ---- C. Naming and formatting features ----
    var_names = [v for v in parsed.variable_names if v]
    avg_var_len = safe_div(sum(len(v) for v in var_names), len(var_names), 0.0)
    unique_idents = set(parsed.all_identifiers)
    avg_ident_len = safe_div(sum(len(v) for v in unique_idents), len(unique_idents), 0.0)
    non_idiomatic_short = [
        v for v in var_names if len(v) <= 2 and v.lower() not in IDIOMATIC_SHORT_NAMES
    ]
    short_var_ratio = safe_div(len(non_idiomatic_short), len(var_names), 0.0)

    fn_consistency, dom_fn_style = _compute_naming_consistency([f.name for f in funcs], "snake_case")
    cls_consistency, dom_cls_style = _compute_naming_consistency([c.name for c in classes], "PascalCase")
    fmt_metrics = _compute_formatting_metrics(parsed)

    ff.naming_formatting = {
        "avg_variable_name_length": round(avg_var_len, 2),
        "avg_identifier_length": round(avg_ident_len, 2),
        "short_var_ratio": round(short_var_ratio, 3),
        "function_naming_consistency": fn_consistency,
        "dominant_function_style": dom_fn_style,
        "class_naming_consistency": cls_consistency,
        "dominant_class_style": dom_cls_style,
        **fmt_metrics,
    }

    # ---- D. Complexity features ----
    cc_total, cc_avg, cc_max, mi_score, cc_source = _compute_complexity_with_radon(parsed)
    rep_ratio, dup_count = _compute_repetition_metrics(parsed.lines)
    sim_avg, sim_max, similar_pairs = _compute_structural_similarity(funcs)

    ff.complexity = {
        "cyclomatic_complexity_total": cc_total,
        "avg_cyclomatic_complexity": cc_avg,
        "max_cyclomatic_complexity": cc_max,
        "complexity_source": cc_source,
        "maintainability_index": mi_score,
        "code_repetition_ratio": rep_ratio,
        "duplicate_line_count": dup_count,
        "structural_similarity_avg": sim_avg,
        "structural_similarity_max": sim_max,
        "similar_function_pairs": similar_pairs,
    }

    # ---- E. Statistical features ----
    tokens = parsed.tokens
    token_values = [val for _, val in tokens]
    token_kinds = [kind for kind, _ in tokens]
    ident_tokens = [val for kind, val in tokens if kind == "IDENT"]

    token_counts = Counter(token_values)
    ident_counts = Counter(ident_tokens)
    total_tok = len(tokens)
    unique_tok = len(token_counts)

    kind_counts = Counter(token_kinds)
    ff.statistical = {
        "total_tokens": total_tok,
        "unique_tokens": unique_tok,
        "token_diversity": round(safe_div(unique_tok, total_tok, 0.0), 3),
        "token_entropy": round(shannon_entropy(token_values), 3),
        "token_kind_entropy": round(shannon_entropy(token_kinds), 3),
        "identifier_count": len(ident_tokens),
        "unique_identifier_count": len(ident_counts),
        "identifier_diversity": round(safe_div(len(ident_counts), len(ident_tokens), 0.0), 3),
        "keyword_ratio": round(safe_div(kind_counts.get("KEYWORD", 0), total_tok, 0.0), 3),
        "operator_ratio": round(safe_div(kind_counts.get("OP", 0), total_tok, 0.0), 3),
        "literal_ratio": round(
            safe_div(kind_counts.get("STRING", 0) + kind_counts.get("NUMBER", 0), total_tok, 0.0),
            3,
        ),
        "function_length_cv": round(coefficient_of_variation(func_lengths), 3),
        "top_tokens": [{"token": t, "count": c} for t, c in token_counts.most_common(12)],
        "top_identifiers": [{"identifier": t, "count": c} for t, c in ident_counts.most_common(12)],
    }

    # ---- Per-function feature records ----
    ff.function_features = _extract_function_features(parsed)
    return ff
