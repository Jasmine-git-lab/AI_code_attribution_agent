"""Report generation and export utilities (JSON, CSV, and readable Text)."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from analyzer.attribution_engine import (
    METHODOLOGY_DISCLAIMER,
    FileAttribution,
    ProjectAttribution,
)
from analyzer.code_parser import ParsedFile
from analyzer.feature_extractor import FileFeatures
from analyzer.file_scanner import ScanResult


def build_project_report(
    scan_result: ScanResult,
    parsed_files: list[ParsedFile],
    file_features: list[FileFeatures],
    file_attributions: list[FileAttribution],
    project_attribution: ProjectAttribution,
) -> dict[str, Any]:
    """Assemble the complete JSON-serializable attribution report dictionary."""
    timestamp = datetime.now(timezone.utc).isoformat()
    file_entries: list[dict[str, Any]] = []

    for parsed, feat, attr in zip(parsed_files, file_features, file_attributions):
        file_entries.append(
            {
                "relative_path": parsed.relative_path,
                "file_name": parsed.file_name,
                "size_bytes": parsed.size_bytes,
                "encoding": parsed.encoding,
                "read_error": parsed.read_error,
                "decode_warning": parsed.decode_warning,
                "ast_parsed": parsed.ast_parsed,
                "syntax_error": (
                    {
                        "lineno": parsed.syntax_error.lineno,
                        "offset": parsed.syntax_error.offset,
                        "message": parsed.syntax_error.message,
                        "line_text": parsed.syntax_error.line_text,
                    }
                    if parsed.syntax_error
                    else None
                ),
                "line_metrics": {
                    "total_lines": parsed.total_lines,
                    "code_lines": parsed.code_lines,
                    "blank_lines": parsed.blank_lines,
                    "comment_only_lines": parsed.comment_only_lines,
                    "inline_comment_lines": parsed.inline_comment_lines,
                    "docstring_lines": parsed.docstring_lines,
                },
                "classes": [
                    {
                        "name": c.name,
                        "lineno": c.lineno,
                        "end_lineno": c.end_lineno,
                        "length": c.length,
                        "num_methods": c.num_methods,
                        "has_docstring": c.has_docstring,
                    }
                    for c in parsed.classes
                ],
                "features": feat.to_dict(),
                "attribution": attr.to_dict(),
            }
        )

    return {
        "report_metadata": {
            "application": "AI Code Attribution Agent",
            "generated_at_utc": timestamp,
            "project_path": str(scan_result.root_path) if scan_result.root_path else "",
            "methodology_mode": project_attribution.methodology_mode,
            "model_version": project_attribution.model_version,
            "model_status": project_attribution.model_status,
            "disclaimer": project_attribution.disclaimer or METHODOLOGY_DISCLAIMER,
        },
        "scan_summary": {
            "discovered_python_files": len(scan_result.files),
            "skipped_files": scan_result.skipped_files,
            "ignored_dirs_encountered": scan_result.ignored_dirs_encountered,
            "scan_errors": scan_result.errors,
            "truncated": scan_result.truncated,
        },
        "project_attribution": project_attribution.to_dict(),
        "files": file_entries,
    }


def generate_json_report(report_data: dict[str, Any]) -> str:
    """Serialize report dictionary into pretty-printed JSON."""
    return json.dumps(report_data, indent=2, ensure_ascii=False)


def generate_csv_report(report_data: dict[str, Any]) -> str:
    """Generate flat CSV report containing file-wise features and heuristic attribution."""
    output = io.StringIO()
    fieldnames = [
        "relative_path",
        "file_name",
        "analysis_status",
        "methodology_mode",
        "classification",
        "confidence_level",
        "ai_probability",
        "human_probability",
        "model_confidence",
        "ai_signal_score",
        "human_signal_score",
        "net_balance",
        "total_lines",
        "code_lines",
        "blank_lines",
        "comment_only_lines",
        "inline_comment_lines",
        "docstring_lines",
        "num_functions",
        "num_classes",
        "avg_function_length",
        "max_function_length",
        "num_loops",
        "num_conditionals",
        "max_nesting_depth",
        "num_imports",
        "num_return_statements",
        "comment_to_code_ratio",
        "docstring_frequency",
        "structured_docstring_ratio",
        "documentation_consistency",
        "todo_fixme_count",
        "type_annotation_ratio",
        "avg_variable_name_length",
        "function_naming_consistency",
        "class_naming_consistency",
        "formatting_consistency",
        "avg_cyclomatic_complexity",
        "max_cyclomatic_complexity",
        "complexity_source",
        "code_repetition_ratio",
        "structural_similarity_max",
        "total_tokens",
        "token_diversity",
        "token_entropy",
        "num_ai_signals",
        "num_human_signals",
        "num_uncertain_signals",
        "explanation",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()

    for entry in report_data.get("files", []):
        lm = entry.get("line_metrics", {})
        feat = entry.get("features", {})
        st = feat.get("structural", {})
        doc = feat.get("documentation", {})
        nf = feat.get("naming_formatting", {})
        cx = feat.get("complexity", {})
        stat = feat.get("statistical", {})
        attr = entry.get("attribution", {})

        writer.writerow(
            {
                "relative_path": entry.get("relative_path", ""),
                "file_name": entry.get("file_name", ""),
                "analysis_status": attr.get("analysis_status", ""),
                "methodology_mode": attr.get("methodology_mode", ""),
                "classification": attr.get("classification", ""),
                "confidence_level": attr.get("confidence_level", ""),
                "ai_probability": "" if attr.get("ai_probability") is None else attr.get("ai_probability"),
                "human_probability": "" if attr.get("human_probability") is None else attr.get("human_probability"),
                "model_confidence": "" if attr.get("model_confidence") is None else attr.get("model_confidence"),
                "ai_signal_score": attr.get("ai_signal_score", 0.0),
                "human_signal_score": attr.get("human_signal_score", 0.0),
                "net_balance": attr.get("net_balance", 0.0),
                "total_lines": lm.get("total_lines", 0),
                "code_lines": lm.get("code_lines", 0),
                "blank_lines": lm.get("blank_lines", 0),
                "comment_only_lines": lm.get("comment_only_lines", 0),
                "inline_comment_lines": lm.get("inline_comment_lines", 0),
                "docstring_lines": lm.get("docstring_lines", 0),
                "num_functions": st.get("num_functions", 0),
                "num_classes": st.get("num_classes", 0),
                "avg_function_length": st.get("avg_function_length", 0.0),
                "max_function_length": st.get("max_function_length", 0),
                "num_loops": st.get("num_loops", 0),
                "num_conditionals": st.get("num_conditionals", 0),
                "max_nesting_depth": st.get("max_nesting_depth", 0),
                "num_imports": st.get("num_imports", 0),
                "num_return_statements": st.get("num_return_statements", 0),
                "comment_to_code_ratio": doc.get("comment_to_code_ratio", 0.0),
                "docstring_frequency": doc.get("docstring_frequency", 0.0),
                "structured_docstring_ratio": doc.get("structured_docstring_ratio", 0.0),
                "documentation_consistency": doc.get("documentation_consistency", 0.0),
                "todo_fixme_count": doc.get("todo_fixme_count", 0),
                "type_annotation_ratio": st.get("type_annotation_ratio", 0.0),
                "avg_variable_name_length": nf.get("avg_variable_name_length", 0.0),
                "function_naming_consistency": nf.get("function_naming_consistency", 0.0),
                "class_naming_consistency": nf.get("class_naming_consistency", 0.0),
                "formatting_consistency": nf.get("formatting_consistency", 0.0),
                "avg_cyclomatic_complexity": cx.get("avg_cyclomatic_complexity", 0.0),
                "max_cyclomatic_complexity": cx.get("max_cyclomatic_complexity", 0.0),
                "complexity_source": cx.get("complexity_source", ""),
                "code_repetition_ratio": cx.get("code_repetition_ratio", 0.0),
                "structural_similarity_max": cx.get("structural_similarity_max", 0.0),
                "total_tokens": stat.get("total_tokens", 0),
                "token_diversity": stat.get("token_diversity", 0.0),
                "token_entropy": stat.get("token_entropy", 0.0),
                "num_ai_signals": len(attr.get("signals_ai", [])),
                "num_human_signals": len(attr.get("signals_human", [])),
                "num_uncertain_signals": len(attr.get("signals_uncertain", [])),
                "explanation": attr.get("explanation", ""),
            }
        )

    return output.getvalue()


def generate_text_report(report_data: dict[str, Any]) -> str:
    """Generate a clean, plain-text summary report with explicit limitations."""
    meta = report_data.get("report_metadata", {})
    proj = report_data.get("project_attribution", {})
    scan = report_data.get("scan_summary", {})
    files = report_data.get("files", [])

    mode_str = meta.get("methodology_mode", "heuristic_only")
    is_ml = mode_str == "ml_random_forest"
    summary_header = (
        "ATTRIBUTION SUMMARY (ML ESTIMATE — NOT VERIFIED AUTHORSHIP %)"
        if is_ml
        else "ATTRIBUTION SUMMARY (HEURISTIC ESTIMATE ONLY)"
    )
    file_header = (
        "FILE-WISE ML ATTRIBUTION BREAKDOWN"
        if is_ml
        else "FILE-WISE HEURISTIC BREAKDOWN"
    )
    score_lines = [
        f"Overall Assessment       : {proj.get('overall_assessment', 'Uncertain / Inconclusive')}",
        f"Overall Confidence       : {proj.get('overall_confidence', 'Low')}",
    ]
    if is_ml and proj.get("weighted_ai_score") is not None:
        score_lines.extend(
            [
                f"Model Version            : {proj.get('model_version', 'unknown')}",
                f"Weighted AI Prob Score   : {proj.get('weighted_ai_score', 0.0)} / 100 (code-line weighted, NOT %)",
                f"Weighted Human Prob Score: {proj.get('weighted_human_score', 0.0)} / 100 (code-line weighted, NOT %)",
            ]
        )
    score_lines.extend(
        [
            f"Mean AI Signal/Prob Score: {proj.get('mean_ai_signal_score', 0.0)} / 100 (NOT authorship %)",
            f"Mean Human Score         : {proj.get('mean_human_signal_score', 0.0)} / 100 (NOT authorship %)",
            f"Mean Net Balance         : {proj.get('mean_net_balance', 0.0):+.1f} (-100 human .. +100 AI)",
            f"Files Human-Likely       : {proj.get('human_likely_files', 0)}",
            f"Files AI-Likely          : {proj.get('ai_likely_files', 0)}",
            f"Files Uncertain          : {proj.get('uncertain_files', 0)}",
        ]
    )

    lines: list[str] = [
        "=" * 78,
        "AI CODE ATTRIBUTION AGENT — ANALYSIS SUMMARY REPORT",
        "=" * 78,
        f"Project Path     : {meta.get('project_path', '')}",
        f"Generated (UTC)  : {meta.get('generated_at_utc', '')}",
        f"Methodology Mode : {mode_str}",
        "",
        "IMPORTANT DISCLAIMER",
        "-" * 78,
        meta.get("disclaimer", METHODOLOGY_DISCLAIMER),
        "",
        "PROJECT OVERVIEW",
        "-" * 78,
        f"Total Python Files Found : {proj.get('total_files', 0)}",
        f"Analyzed (Sufficient)    : {proj.get('analyzed_files', 0)}",
        f"Too Small (< threshold)  : {proj.get('too_small_files', 0)}",
        f"Syntax Error Files       : {proj.get('syntax_error_files', 0)}",
        f"Unreadable Files         : {proj.get('read_error_files', 0)}",
        f"Total Lines              : {proj.get('total_lines', 0)}",
        f"  Code Lines             : {proj.get('total_code_lines', 0)}",
        f"  Docstring Lines        : {proj.get('total_docstring_lines', 0)}",
        f"  Comment Lines          : {proj.get('total_comment_lines', 0)}",
        f"  Blank Lines            : {proj.get('total_blank_lines', 0)}",
        f"Functions                : {proj.get('total_functions', 0)}",
        f"Classes                  : {proj.get('total_classes', 0)}",
        "",
        summary_header,
        "-" * 78,
        *score_lines,
        "",
        proj.get("summary_text", ""),
        "",
    ]

    if scan.get("ignored_dirs_encountered"):
        lines.append(f"Ignored Directories Found: {', '.join(scan['ignored_dirs_encountered'])}")
    if scan.get("skipped_files"):
        lines.append(f"Skipped Files Count      : {len(scan['skipped_files'])}")
    lines.extend(["", file_header, "-" * 78])

    for entry in files:
        attr = entry.get("attribution", {})
        lm = entry.get("line_metrics", {})
        lines.append(
            f"- {entry.get('relative_path', '')} | {lm.get('total_lines', 0)} lines "
            f"({lm.get('code_lines', 0)} code) | {attr.get('classification', '')} "
            f"| Confidence: {attr.get('confidence_level', '')} "
            f"| AI:{attr.get('ai_signal_score', 0):.1f} / Human:{attr.get('human_signal_score', 0):.1f}"
        )
        lines.append(f"  Reason: {attr.get('explanation', '')}")

    lines.extend(["", "=" * 78, "END OF REPORT", "=" * 78])
    return "\n".join(lines)


def save_report_bundle(report_data: dict[str, Any], output_dir: str | Path) -> dict[str, Path]:
    """Save JSON, CSV, and TXT report files into `output_dir` using timestamped names."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = out_path / f"attribution_report_{stamp}.json"
    csv_path = out_path / f"attribution_files_{stamp}.csv"
    txt_path = out_path / f"attribution_summary_{stamp}.txt"

    json_path.write_text(generate_json_report(report_data), encoding="utf-8")
    csv_path.write_text(generate_csv_report(report_data), encoding="utf-8")
    txt_path.write_text(generate_text_report(report_data), encoding="utf-8")

    return {"json": json_path, "csv": csv_path, "txt": txt_path}
