"""AI Code Attribution Agent — Streamlit Dashboard.

Runs locally without Git, databases, or paid API keys. Analyses completed Python
projects using AST parsing, optional Radon complexity metrics, and a transparent
heuristic attribution engine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from analyzer.attribution_engine import (
    LABEL_AI,
    LABEL_HUMAN,
    LABEL_ML_AI,
    LABEL_ML_HUMAN,
    LABEL_UNCERTAIN,
    METHODOLOGY_DISCLAIMER,
    ML_METHODOLOGY_DISCLAIMER,
    AttributionEngine,
)
from analyzer.code_parser import ParsedFile, parse_python_file
from analyzer.feature_extractor import HAS_RADON, FileFeatures, extract_file_features
from analyzer.file_scanner import scan_python_files
from analyzer.ml_model import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH, MLAttributionModel, get_model_status
from analyzer.report_generator import (
    build_project_report,
    generate_csv_report,
    generate_json_report,
    generate_text_report,
    save_report_bundle,
)
from utils.helpers import DEFAULT_IGNORE_DIRS, format_bytes, pick_folder_dialog

try:
    import plotly.express as px
    import plotly.graph_objects as go

    HAS_PLOTLY = True
except Exception:
    px = None
    go = None
    HAS_PLOTLY = False

APP_ROOT = Path(__file__).resolve().parent
DEMO_PROJECT_DIR = APP_ROOT / "sample_projects" / "demo_mixed_project"
REPORTS_DIR = APP_ROOT / "reports"

# Consistent, accessible semantic palette
COLOR_HUMAN = "#2563EB"      # Calm blue
COLOR_AI = "#D97706"         # Amber / caution
COLOR_UNCERTAIN = "#64748B"  # Neutral slate
COLOR_ACCENT = "#0F766E"     # Teal accent


def _inject_styles() -> None:
    """Apply clean, professional CSS compatible with both light and dark Streamlit themes."""
    st.markdown(
        """
        <style>
        .main-header {
            padding: 1.15rem 1.4rem;
            border-radius: 12px;
            border: 1px solid rgba(100, 116, 139, 0.25);
            background: linear-gradient(135deg, rgba(15, 118, 110, 0.12), rgba(37, 99, 235, 0.08));
            margin-bottom: 1rem;
        }
        .main-header h1 {
            margin: 0 0 0.25rem 0;
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }
        .main-header p {
            margin: 0;
            opacity: 0.85;
            font-size: 0.96rem;
        }
        .mode-badge {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(217, 119, 6, 0.16);
            color: #B45309;
            border: 1px solid rgba(217, 119, 6, 0.35);
            margin-top: 0.45rem;
        }
        .status-pill {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-bottom: 0.4rem;
        }
        .pill-human {
            background: rgba(37, 99, 235, 0.14);
            color: #2563EB;
            border: 1px solid rgba(37, 99, 235, 0.35);
        }
        .pill-ai {
            background: rgba(217, 119, 6, 0.16);
            color: #D97706;
            border: 1px solid rgba(217, 119, 6, 0.35);
        }
        .pill-uncertain {
            background: rgba(100, 116, 139, 0.16);
            color: #64748B;
            border: 1px solid rgba(100, 116, 139, 0.35);
        }
        .metric-card {
            padding: 0.85rem 1rem;
            border-radius: 10px;
            border: 1px solid rgba(100, 116, 139, 0.22);
            background: rgba(148, 163, 184, 0.06);
            margin-bottom: 0.6rem;
        }
        .metric-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            opacity: 0.72;
            margin-bottom: 0.2rem;
        }
        .metric-value {
            font-size: 1.45rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .metric-sub {
            font-size: 0.76rem;
            opacity: 0.7;
            margin-top: 0.15rem;
        }
        .disclaimer-box {
            padding: 0.85rem 1.05rem;
            border-radius: 10px;
            border-left: 4px solid #D97706;
            background: rgba(217, 119, 6, 0.09);
            font-size: 0.9rem;
            margin: 0.6rem 0 1rem 0;
        }
        .signal-card {
            padding: 0.65rem 0.85rem;
            border-radius: 8px;
            border: 1px solid rgba(100, 116, 139, 0.2);
            background: rgba(148, 163, 184, 0.05);
            margin-bottom: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _metric_card(label: str, value: str | int, subtitle: str = "") -> None:
    sub_html = f'<div class="metric-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def _load_ml_model_cached(model_path_str: str, mtime: float) -> MLAttributionModel | None:
    """Load saved RandomForest model bundle, automatically invalidating on file update."""
    _ = mtime
    return MLAttributionModel.load(model_path_str)


def _get_loaded_ml_model() -> tuple[MLAttributionModel | None, dict[str, Any]]:
    status = get_model_status(DEFAULT_MODEL_PATH, DEFAULT_METADATA_PATH)
    if not status["is_trained"]:
        return None, status
    try:
        mtime = DEFAULT_MODEL_PATH.stat().st_mtime
    except OSError:
        mtime = 0.0
    model = _load_ml_model_cached(str(DEFAULT_MODEL_PATH), mtime)
    if model is None:
        return None, {
            "is_trained": False,
            "status_label": "ML model file could not be loaded",
            "model_path": str(DEFAULT_MODEL_PATH),
            "metadata": {},
        }
    return model, status


def _classification_pill(label: str) -> str:
    if label in {LABEL_HUMAN, LABEL_ML_HUMAN}:
        cls = "pill-human"
    elif label in {LABEL_AI, LABEL_ML_AI}:
        cls = "pill-ai"
    else:
        cls = "pill-uncertain"
    return f'<span class="status-pill {cls}">{label}</span>'


def _short_label(label: str) -> str:
    if label == LABEL_ML_HUMAN:
        return "Human-Likely (ML)"
    if label == LABEL_ML_AI:
        return "AI-Likely (ML)"
    if label == LABEL_HUMAN:
        return "Human-Likely (Heuristic)"
    if label == LABEL_AI:
        return "AI-Likely (Heuristic)"
    return "Uncertain / Inconclusive"


def _run_analysis(
    project_path: str,
    extra_ignores: list[str],
    max_files: int,
    min_code_lines: int,
    decision_margin: float,
    analysis_mode: str = "auto",
    ml_uncertainty_threshold: float = 0.62,
    ml_model: MLAttributionModel | None = None,
) -> dict[str, Any]:
    """Execute full scan -> parse -> extract -> attribute -> report pipeline."""
    scan_result = scan_python_files(
        project_path,
        extra_ignore_dirs=extra_ignores,
        max_files=max_files,
    )
    if not scan_result.is_valid:
        return {"ok": False, "errors": scan_result.errors, "scan_result": scan_result}

    if scan_result.is_empty:
        return {
            "ok": False,
            "errors": [
                "No Python (.py) files were found in the selected directory "
                "(after excluding ignored folders such as .venv, __pycache__, and .git)."
            ],
            "scan_result": scan_result,
        }

    engine = AttributionEngine(
        min_code_lines=min_code_lines,
        decision_margin=decision_margin,
        ml_model=ml_model,
        analysis_mode=analysis_mode,
        ml_uncertainty_threshold=ml_uncertainty_threshold,
    )
    parsed_files: list[ParsedFile] = []
    file_features: list[FileFeatures] = []
    file_attributions = []

    progress = st.progress(0.0, text="Scanning and analysing Python files…")
    total = len(scan_result.files)
    for idx, scanned in enumerate(scan_result.files, start=1):
        parsed = parse_python_file(scanned.path, relative_path=scanned.relative_path)
        features = extract_file_features(parsed)
        attribution = engine.evaluate_file(parsed, features)

        parsed_files.append(parsed)
        file_features.append(features)
        file_attributions.append(attribution)

        if total <= 25 or idx % max(1, total // 25) == 0 or idx == total:
            progress.progress(idx / total, text=f"Analysed {idx}/{total}: {scanned.relative_path}")
    progress.empty()

    project_attr = engine.summarize_project(parsed_files, file_attributions)
    report_data = build_project_report(
        scan_result,
        parsed_files,
        file_features,
        file_attributions,
        project_attr,
    )

    return {
        "ok": True,
        "scan_result": scan_result,
        "parsed_files": parsed_files,
        "file_features": file_features,
        "file_attributions": file_attributions,
        "project_attribution": project_attr,
        "report_data": report_data,
    }


def _build_files_dataframe(results: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for parsed, feat, attr in zip(
        results["parsed_files"],
        results["file_features"],
        results["file_attributions"],
    ):
        rows.append(
            {
                "File": parsed.relative_path,
                "Status": attr.analysis_status,
                "Mode": attr.methodology_mode,
                "Classification": _short_label(attr.classification),
                "Confidence": attr.confidence_level,
                "AI Score": round(attr.ai_signal_score, 1),
                "Human Score": round(attr.human_signal_score, 1),
                "Net Balance": round(attr.net_balance, 1),
                "Total Lines": parsed.total_lines,
                "Code Lines": parsed.code_lines,
                "Comments": parsed.comment_only_lines + parsed.inline_comment_lines,
                "Functions": feat.structural["num_functions"],
                "Classes": feat.structural["num_classes"],
                "Docstring %": round(feat.documentation["docstring_frequency"] * 100, 1),
                "Type Hints %": round(feat.structural["type_annotation_ratio"] * 100, 1),
                "Avg CC": feat.complexity["avg_cyclomatic_complexity"],
                "Max Nesting": feat.structural["max_nesting_depth"],
                "Fmt Score": feat.naming_formatting["formatting_consistency"],
                "TODO/FIXME": feat.documentation["todo_fixme_count"],
                "Explanation": attr.explanation,
            }
        )
    return pd.DataFrame(rows)


def _render_overview_tab(results: dict[str, Any]) -> None:
    proj = results["project_attribution"]
    scan = results["scan_result"]

    st.subheader("1. Project Overview")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _metric_card("Python Files Found", proj.total_files, f"{proj.analyzed_files} sufficiently sized")
    with c2:
        _metric_card("Total Lines", f"{proj.total_lines:,}", f"{proj.total_code_lines:,} code lines")
    with c3:
        _metric_card("Functions", proj.total_functions, f"{proj.total_classes} classes")
    with c4:
        _metric_card("Docs & Comments", f"{proj.total_comment_lines + proj.total_docstring_lines:,}", f"{proj.total_blank_lines:,} blank lines")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        _metric_card("Analyzed Files", proj.analyzed_files, "≥ min code lines")
    with c6:
        _metric_card("Too Small / Skipped", proj.too_small_files, "Marked Uncertain")
    with c7:
        _metric_card("Syntax Errors", proj.syntax_error_files, "Gracefully handled")
    with c8:
        _metric_card("Unreadable Files", proj.read_error_files, "Read/binary errors")

    st.markdown("#### Scan Environment & Diagnostics")
    info_col1, info_col2 = st.columns(2)
    with info_col1:
        st.write(f"**Project Path:** `{scan.root_path}`")
        st.write(f"**Complexity Backend:** `{'Radon + AST' if HAS_RADON else 'AST McCabe Fallback (Radon not installed)'}`")
        st.write(f"**Charting Backend:** `{'Plotly' if HAS_PLOTLY else 'Streamlit Native Fallback'}`")
    with info_col2:
        ignored = ", ".join(scan.ignored_dirs_encountered) if scan.ignored_dirs_encountered else "None encountered"
        st.write(f"**Ignored Directories Encountered:** `{ignored}`")
        if scan.truncated:
            st.warning("Project exceeded the configured `max_files` limit. Some files were skipped.")
        if scan.skipped_files:
            with st.expander(f"Skipped Files ({len(scan.skipped_files)})"):
                st.dataframe(pd.DataFrame(scan.skipped_files), use_container_width=True, hide_index=True)

    if proj.syntax_error_files > 0 or proj.read_error_files > 0:
        issues = [
            {
                "File": p.relative_path,
                "Issue": "Read Error" if p.read_error else "Syntax Error",
                "Line": p.syntax_error.lineno if p.syntax_error else None,
                "Details": p.read_error or (p.syntax_error.message if p.syntax_error else ""),
            }
            for p in results["parsed_files"]
            if p.read_error or not p.ast_parsed
        ]
        with st.expander(f"Parse & Read Issues ({len(issues)})", expanded=True):
            st.dataframe(pd.DataFrame(issues), use_container_width=True, hide_index=True)


def _render_ml_status_panel(model_status: dict[str, Any], expanded: bool = False) -> None:
    """Display honest ML model training status, dataset counts, metrics, and limitations."""
    is_trained = bool(model_status.get("is_trained"))
    meta = model_status.get("metadata", {}) or {}
    if not is_trained:
        st.warning(
            "**ML Model Status: ML model not trained.** "
            "No trained RandomForest bundle was found at `models/rf_attribution_model.joblib`. "
            "Run `python train_model.py` to train on `AggressiveBag/VKR_Dataset`. "
            "Heuristic analysis remains available as a separate fallback."
        )
        return

    metrics = meta.get("metrics", {}) or {}
    cv = meta.get("cross_validation", {}) or {}
    with st.expander(
        f"🤖 ML Model Status: Trained (`v{meta.get('model_version', '1.0.0')}`) — "
        f"{meta.get('dataset_source', 'VKR_Dataset')}",
        expanded=expanded,
    ):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            _metric_card("Dataset Feature Rows", f"{meta.get('total_training_feature_rows', 0):,}", meta.get("split_strategy", ""))
        with c2:
            _metric_card("Human Samples (0)", f"{meta.get('human_samples', 0):,}", f"Test rows: {meta.get('test_samples', 0):,}")
        with c3:
            _metric_card("AI Samples (1)", f"{meta.get('ai_samples', 0):,}", f"Train rows: {meta.get('train_samples', 0):,}")
        with c4:
            _metric_card("Model Version", f"v{meta.get('model_version', '1.0.0')}", "RandomForest Pipeline")

        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            _metric_card("Test Accuracy", f"{metrics.get('accuracy', 0.0):.3f}", "Held-out split")
        with m2:
            _metric_card("Precision (AI)", f"{metrics.get('precision_ai', 0.0):.3f}", "Label 1")
        with m3:
            _metric_card("Recall (AI)", f"{metrics.get('recall_ai', 0.0):.3f}", "Label 1")
        with m4:
            _metric_card("F1-Score (AI)", f"{metrics.get('f1_ai', 0.0):.3f}", "Label 1")
        with m5:
            auc = metrics.get("roc_auc")
            _metric_card("ROC-AUC", f"{auc:.3f}" if auc is not None else "N/A", "Held-out split")

        if cv.get("performed"):
            st.caption(
                f"**Cross-validation:** `{cv.get('strategy')}` → "
                f"F1 = **{cv.get('f1_mean', 0.0):.4f} ± {cv.get('f1_std', 0.0):.4f}**, "
                f"Accuracy = **{cv.get('accuracy_mean', 0.0):.4f} ± {cv.get('accuracy_std', 0.0):.4f}**"
            )
        leak = meta.get("leakage_checks", {}) or {}
        st.caption(
            f"**Leakage Checks:** `question_id` disjoint = `{leak.get('question_id_disjoint')}` | "
            f"`code_hash` disjoint = `{leak.get('code_hash_disjoint')}` | "
            f"Train/Test `question_id`s = `{meta.get('train_question_ids', 0)}` / `{meta.get('test_question_ids', 0)}`"
        )
        cm = metrics.get("confusion_matrix")
        if cm:
            cm_df = pd.DataFrame(
                cm,
                index=["True Human (0)", "True AI (1)"],
                columns=["Pred Human (0)", "Pred AI (1)"],
            )
            st.markdown("**Held-Out Confusion Matrix**")
            st.dataframe(cm_df, use_container_width=True)
        st.info(meta.get("domain_limitation", ML_METHODOLOGY_DISCLAIMER))


def _render_attribution_summary_tab(results: dict[str, Any]) -> None:
    proj = results["project_attribution"]
    is_ml = proj.methodology_mode == "ml_random_forest"

    st.subheader(
        "2. Attribution Summary (RandomForest ML Estimate)"
        if is_ml
        else "2. Attribution Summary (Heuristic Estimate)"
    )
    disclaimer_text = proj.disclaimer or (ML_METHODOLOGY_DISCLAIMER if is_ml else METHODOLOGY_DISCLAIMER)
    st.markdown(
        f'<div class="disclaimer-box"><strong>⚠️ Honest Attribution Notice:</strong> {disclaimer_text}</div>',
        unsafe_allow_html=True,
    )

    if proj.model_status:
        _render_ml_status_panel(proj.model_status, expanded=False)

    top_left, top_right = st.columns([1.4, 1])
    with top_left:
        st.markdown("#### Overall Project Assessment")
        st.markdown(_classification_pill(proj.overall_assessment), unsafe_allow_html=True)
        st.write(proj.summary_text)
        mode_caption = (
            f"RandomForest ML Pipeline (`v{proj.model_version or '1.0.0'}`)"
            if is_ml
            else ("ML Model Unavailable (No Prediction Made)" if proj.methodology_mode == "ml_unavailable" else "Heuristic Signal Engine (Fallback)")
        )
        st.caption(f"**Confidence:** `{proj.overall_confidence}` | **Mode:** {mode_caption}")

    with top_right:
        m1, m2 = st.columns(2)
        if is_ml and proj.weighted_ai_score is not None:
            with m1:
                _metric_card("Weighted AI Prob", f"{proj.weighted_ai_score:.1f}/100", "By code lines, NOT %")
            with m2:
                _metric_card("Weighted Human Prob", f"{proj.weighted_human_score:.1f}/100", "By code lines, NOT %")
            _metric_card(
                "Analyzed Code Lines",
                f"{proj.analyzed_code_lines:,}",
                f"Mean p(AI)={proj.mean_ai_signal_score:.1f} vs p(Human)={proj.mean_human_signal_score:.1f}",
            )
        else:
            with m1:
                _metric_card("Mean AI Signal", f"{proj.mean_ai_signal_score:.1f}/100", "Signal strength, NOT %")
            with m2:
                _metric_card("Mean Human Signal", f"{proj.mean_human_signal_score:.1f}/100", "Signal strength, NOT %")
            _metric_card(
                "Mean Net Signal Balance",
                f"{proj.mean_net_balance:+.1f}",
                "−100 (human signals) ↔ +100 (AI signals)",
            )

    st.markdown("#### File Classification Counts (Not Authorship Percentages)")
    k1, k2, k3 = st.columns(3)
    with k1:
        _metric_card("Human-Likely Files", proj.human_likely_files, "ML estimate" if is_ml else "Heuristic estimate")
    with k2:
        _metric_card("AI-Likely Files", proj.ai_likely_files, "ML estimate" if is_ml else "Heuristic estimate")
    with k3:
        _metric_card("Uncertain / Inconclusive", proj.uncertain_files, "Sparse, mixed, or error")

    with st.expander("Methodology Notes & Why Exact 'AI % Written' Is Not Claimed"):
        st.markdown(
            """
            - **Trained ML model vs heuristic fallback:** When a real RandomForest model trained on
              `AggressiveBag/VKR_Dataset` (split by `question_id` with exact duplicate removal) is saved in
              `models/`, it runs using the exact same `feature_extractor.py` pipeline. Heuristic analysis remains
              available as a separate fallback mode.
            - **No fabricated accuracy or authorship %:** Even when 50% of files lean Human-likely, a project is
              **not** guaranteed to be 50% human-written. Code-line weighting gives a fairer file-size summary,
              yet model probabilities remain statistical estimates affected by domain shift (single snippets vs full projects).
            - **Uncertainty threshold:** Files with probabilities near 0.5, too few code lines, or syntax errors
              are marked **Uncertain / Inconclusive**.
            """
        )


def _render_file_analysis_tab(df: pd.DataFrame) -> None:
    st.subheader("3. File-wise Attribution Analysis")

    fcol1, fcol2, fcol3 = st.columns([1.6, 1.2, 1])
    with fcol1:
        search_q = st.text_input("Filter by file path", placeholder="e.g. parser, utils, api/")
    with fcol2:
        label_filter = st.multiselect(
            "Filter by classification",
            options=sorted(df["Classification"].unique().tolist()),
            default=sorted(df["Classification"].unique().tolist()),
        )
    with fcol3:
        sort_by = st.selectbox(
            "Sort by",
            options=["Net Balance", "AI Score", "Human Score", "Code Lines", "File", "Avg CC"],
            index=0,
        )

    filtered = df.copy()
    if search_q.strip():
        filtered = filtered[filtered["File"].str.contains(search_q.strip(), case=False, na=False)]
    if label_filter:
        filtered = filtered[filtered["Classification"].isin(label_filter)]
    else:
        filtered = filtered.iloc[0:0]

    ascending = sort_by == "File"
    filtered = filtered.sort_values(by=sort_by, ascending=ascending)

    st.caption(f"Showing **{len(filtered)}** of **{len(df)}** files.")
    display_cols = [
        "File",
        "Classification",
        "Confidence",
        "AI Score",
        "Human Score",
        "Net Balance",
        "Total Lines",
        "Code Lines",
        "Functions",
        "Classes",
        "Docstring %",
        "Type Hints %",
        "Avg CC",
        "Mode",
        "Status",
    ]
    st.dataframe(
        filtered[display_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "AI Score": st.column_config.ProgressColumn("AI Score", min_value=0, max_value=100, format="%.1f"),
            "Human Score": st.column_config.ProgressColumn("Human Score", min_value=0, max_value=100, format="%.1f"),
            "Docstring %": st.column_config.NumberColumn("Docstring %", format="%.1f%%"),
            "Type Hints %": st.column_config.NumberColumn("Type Hints %", format="%.1f%%"),
        },
    )


def _render_features_tab(results: dict[str, Any]) -> None:
    st.subheader("4. Extracted Code Features (Categories A–E)")
    st.info(
        "These measurable code features are **observable indicators only** — they do not prove AI or human authorship."
    )

    tab_a, tab_b, tab_c, tab_d, tab_e = st.tabs(
        [
            "A. Structural",
            "B. Documentation",
            "C. Naming & Formatting",
            "D. Complexity & Repetition",
            "E. Statistical & Tokens",
        ]
    )

    feats: list[FileFeatures] = results["file_features"]

    with tab_a:
        rows = [{"File": f.relative_path, **f.structural} for f in feats]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with tab_b:
        rows = [{"File": f.relative_path, **f.documentation} for f in feats]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with tab_c:
        rows = [{"File": f.relative_path, **f.naming_formatting} for f in feats]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with tab_d:
        rows = [
            {
                "File": f.relative_path,
                **{k: v for k, v in f.complexity.items() if k != "similar_function_pairs"},
                "similar_pairs_count": len(f.complexity.get("similar_function_pairs", [])),
            }
            for f in feats
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with tab_e:
        rows = [
            {
                "File": f.relative_path,
                **{
                    k: v
                    for k, v in f.statistical.items()
                    if k not in {"top_tokens", "top_identifiers"}
                },
            }
            for f in feats
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Function-level feature explorer
    st.markdown("#### Per-Function Measurable Features")
    fn_rows: list[dict[str, Any]] = []
    for f in feats:
        for fn in f.function_features:
            fn_rows.append({"File": f.relative_path, **fn.to_dict()})
    if fn_rows:
        st.dataframe(pd.DataFrame(fn_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No functions or methods were extracted in the analysed files.")


def _render_charts_tab(results: dict[str, Any], df: pd.DataFrame) -> None:
    st.subheader("5. Visual Charts")
    proj = results["project_attribution"]

    if not HAS_PLOTLY:
        st.warning("Plotly is not installed; rendering basic Streamlit fallback charts.")
        counts_df = pd.DataFrame(
            {
                "Category": ["Human-Likely", "AI-Likely", "Uncertain"],
                "Files": [proj.human_likely_files, proj.ai_likely_files, proj.uncertain_files],
            }
        ).set_index("Category")
        st.bar_chart(counts_df)
        st.bar_chart(df.set_index("File")[["AI Score", "Human Score"]])
        return

    is_ml = proj.methodology_mode == "ml_random_forest"
    c1, c2 = st.columns([1, 1.35])
    with c1:
        # Donut chart of FILE COUNTS
        labels = [
            "Human-Likely (ML)" if is_ml else "Human-Likely (Heuristic)",
            "AI-Likely (ML)" if is_ml else "AI-Likely (Heuristic)",
            "Uncertain / Inconclusive",
        ]
        values = [proj.human_likely_files, proj.ai_likely_files, proj.uncertain_files]
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=labels,
                    values=values,
                    hole=0.52,
                    marker=dict(colors=[COLOR_HUMAN, COLOR_AI, COLOR_UNCERTAIN]),
                    textinfo="label+value",
                    hovertemplate="%{label}: %{value} file(s)<extra></extra>",
                )
            ]
        )
        fig_donut.update_layout(
            title="File Classification Counts (ML Estimate)" if is_ml else "File Classification Counts (Heuristic Only)",
            margin=dict(t=45, b=20, l=15, r=15),
            legend=dict(orientation="h", yanchor="bottom", y=-0.2),
            height=360,
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with c2:
        # Line composition stacked bar (factual measurements, not attribution!)
        line_data = pd.DataFrame(
            {
                "Category": ["Code Lines", "Docstring Lines", "Comment Lines", "Blank Lines"],
                "Lines": [
                    proj.total_code_lines,
                    proj.total_docstring_lines,
                    proj.total_comment_lines,
                    proj.total_blank_lines,
                ],
            }
        )
        fig_lines = px.bar(
            line_data,
            x="Category",
            y="Lines",
            title="Project Line Composition (Measured Evidence)",
            text="Lines",
            color="Category",
            color_discrete_sequence=["#0F766E", "#2563EB", "#D97706", "#94A3B8"],
        )
        fig_lines.update_traces(textposition="outside")
        fig_lines.update_layout(showlegend=False, height=360, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig_lines, use_container_width=True)

    # File-wise comparison: AI vs Human signal strength
    analyzed_df = df[df["Status"] == "analyzed"].copy()
    if not analyzed_df.empty:
        # Show top 30 by absolute balance if project is large
        chart_df = analyzed_df.reindex(
            analyzed_df["Net Balance"].abs().sort_values(ascending=False).index
        ).head(30)
        chart_df = chart_df.sort_values("Net Balance")

        fig_balance = go.Figure()
        fig_balance.add_trace(
            go.Bar(
                y=chart_df["File"],
                x=-chart_df["Human Score"],
                name="Human-Like Probability × 100" if is_ml else "Human-Like Signal Strength",
                orientation="h",
                marker_color=COLOR_HUMAN,
                hovertemplate="%{y}<br>Human score: %{customdata:.1f}/100<extra></extra>",
                customdata=chart_df["Human Score"],
            )
        )
        fig_balance.add_trace(
            go.Bar(
                y=chart_df["File"],
                x=chart_df["AI Score"],
                name="AI-Like Probability × 100" if is_ml else "AI-Like Signal Strength",
                orientation="h",
                marker_color=COLOR_AI,
                hovertemplate="%{y}<br>AI score: %{x:.1f}/100<extra></extra>",
            )
        )
        fig_balance.update_layout(
            title=(
                "File-wise RandomForest Score Comparison (Left = Human-like, Right = AI-like)"
                if is_ml
                else "File-wise Heuristic Signal Comparison (Left = Human-like, Right = AI-like)"
            ),
            barmode="overlay",
            xaxis=dict(title="Model Score (0–100, NOT guaranteed authorship %)" if is_ml else "Signal Strength (0–100, NOT probability)", range=[-105, 105]),
            yaxis=dict(title=""),
            height=max(340, 28 * len(chart_df) + 120),
            margin=dict(t=50, b=35, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_balance, use_container_width=True)

        color_map = {
            "Human-Likely (ML)": COLOR_HUMAN,
            "AI-Likely (ML)": COLOR_AI,
            "Human-Likely (Heuristic)": COLOR_HUMAN,
            "AI-Likely (Heuristic)": COLOR_AI,
            "Uncertain / Inconclusive": COLOR_UNCERTAIN,
        }
        c3, c4 = st.columns(2)
        with c3:
            fig_scatter = px.scatter(
                analyzed_df,
                x="Avg CC",
                y="Docstring %",
                size="Code Lines",
                color="Classification",
                hover_name="File",
                color_discrete_map=color_map,
                title="Complexity vs Docstring Coverage (Size = Code Lines)",
                height=380,
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        with c4:
            fig_fmt = px.scatter(
                analyzed_df,
                x="Fmt Score",
                y="Type Hints %",
                size="Code Lines",
                color="Classification",
                hover_name="File",
                color_discrete_map=color_map,
                title="Formatting Consistency vs Type Annotation Coverage",
                height=380,
            )
            st.plotly_chart(fig_fmt, use_container_width=True)
    else:
        st.info("No files met the minimum code-line threshold for signal comparison charts.")

    # Project-level top identifiers bar chart
    ident_totals: dict[str, int] = {}
    for f in results["file_features"]:
        for item in f.statistical.get("top_identifiers", []):
            name = item["identifier"]
            ident_totals[name] = ident_totals.get(name, 0) + item["count"]
    if ident_totals:
        top_idents = sorted(ident_totals.items(), key=lambda x: -x[1])[:15]
        idf = pd.DataFrame(top_idents, columns=["Identifier", "Count"])
        fig_idents = px.bar(
            idf,
            x="Identifier",
            y="Count",
            title="Top 15 Identifiers Across Project (Statistical Signal)",
            color_discrete_sequence=[COLOR_ACCENT],
            height=320,
        )
        st.plotly_chart(fig_idents, use_container_width=True)


def _render_evidence_tab(results: dict[str, Any]) -> None:
    st.subheader("6. Detailed File Evidence & Source Inspection")

    parsed_list: list[ParsedFile] = results["parsed_files"]
    feat_list: list[FileFeatures] = results["file_features"]
    attr_list = results["file_attributions"]

    options = [p.relative_path for p in parsed_list]
    selected_path = st.selectbox("Select a Python file to inspect evidence", options=options)
    idx = options.index(selected_path)

    parsed = parsed_list[idx]
    feat = feat_list[idx]
    attr = attr_list[idx]

    # File summary header
    st.markdown(_classification_pill(attr.classification), unsafe_allow_html=True)
    st.write(f"**Explanation:** {attr.explanation}")
    st.caption(f"**Confidence:** `{attr.confidence_level}` — {attr.confidence_reason}")

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        _metric_card("Total Lines", parsed.total_lines, f"{parsed.code_lines} code")
    with m2:
        _metric_card("Functions / Classes", f"{len(parsed.functions)} / {len(parsed.classes)}")
    with m3:
        _metric_card("AI Signal", f"{attr.ai_signal_score:.1f}/100")
    with m4:
        _metric_card("Human Signal", f"{attr.human_signal_score:.1f}/100")
    with m5:
        _metric_card("Encoding", parsed.encoding, format_bytes(parsed.size_bytes))

    if parsed.read_error:
        st.error(f"Read Error: {parsed.read_error}")
    if parsed.decode_warning:
        st.warning(parsed.decode_warning)
    if parsed.syntax_error:
        st.error(
            f"Syntax Error on line {parsed.syntax_error.lineno}: {parsed.syntax_error.message}"
        )

    # Expandable signal buckets
    with st.expander(f"AI-Like Signals ({len(attr.signals_ai)})", expanded=bool(attr.signals_ai)):
        if not attr.signals_ai:
            st.caption("No AI-like heuristic thresholds were triggered for this file.")
        for sig in attr.signals_ai:
            st.markdown(
                f"""
                <div class="signal-card">
                    <strong>{sig.feature.replace('_', ' ').title()}</strong>
                    &nbsp;·&nbsp; <code>{sig.observed_value}</code>
                    &nbsp;·&nbsp; weight: <code>+{sig.weight:.1f}</code><br/>
                    <span style="opacity:0.85;font-size:0.88rem;">{sig.explanation}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander(f"Human-Like Signals ({len(attr.signals_human)})", expanded=bool(attr.signals_human)):
        if not attr.signals_human:
            st.caption("No human-like heuristic thresholds were triggered for this file.")
        for sig in attr.signals_human:
            st.markdown(
                f"""
                <div class="signal-card">
                    <strong>{sig.feature.replace('_', ' ').title()}</strong>
                    &nbsp;·&nbsp; <code>{sig.observed_value}</code>
                    &nbsp;·&nbsp; weight: <code>+{sig.weight:.1f}</code><br/>
                    <span style="opacity:0.85;font-size:0.88rem;">{sig.explanation}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander(f"Uncertain / Neutral Signals ({len(attr.signals_uncertain)})", expanded=bool(attr.signals_uncertain)):
        if not attr.signals_uncertain:
            st.caption("No specific neutral/ambiguous signals recorded.")
        for sig in attr.signals_uncertain:
            st.markdown(
                f"""
                <div class="signal-card">
                    <strong>{sig.feature.replace('_', ' ').title()}</strong>
                    &nbsp;·&nbsp; <code>{sig.observed_value}</code><br/>
                    <span style="opacity:0.85;font-size:0.88rem;">{sig.explanation}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Functions, classes, comments, similar pairs, tokens
    with st.expander(f"Extracted Functions ({len(parsed.functions)}) & Classes ({len(parsed.classes)})"):
        if feat.function_features:
            st.markdown("**Functions / Methods**")
            st.dataframe(
                pd.DataFrame([fn.to_dict() for fn in feat.function_features]),
                use_container_width=True,
                hide_index=True,
            )
        if parsed.classes:
            st.markdown("**Classes**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Name": c.name,
                            "Lines": f"{c.lineno}–{c.end_lineno}",
                            "Length": c.length,
                            "Methods": c.num_methods,
                            "Bases": c.num_bases,
                            "Has Docstring": c.has_docstring,
                        }
                        for c in parsed.classes
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        if not feat.function_features and not parsed.classes:
            st.caption("No functions or classes found in this file.")

    with st.expander(f"Comments ({len(parsed.comments)}) & Structural Similarity"):
        if parsed.comments:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Line": c.lineno,
                            "Type": "Inline" if c.is_inline else "Full-line",
                            "Text": c.text,
                        }
                        for c in parsed.comments
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No `#` comments found in this file.")
        sim_pairs = feat.complexity.get("similar_function_pairs", [])
        if sim_pairs:
            st.markdown("**High Structural Similarity Function Pairs (AST 3-gram Jaccard ≥ 0.65)**")
            st.dataframe(pd.DataFrame(sim_pairs), use_container_width=True, hide_index=True)

    with st.expander("Token & Identifier Frequency Evidence"):
        tc1, tc2 = st.columns(2)
        with tc1:
            st.markdown("**Top Tokens**")
            if feat.statistical.get("top_tokens"):
                st.dataframe(pd.DataFrame(feat.statistical["top_tokens"]), use_container_width=True, hide_index=True)
        with tc2:
            st.markdown("**Top Identifiers**")
            if feat.statistical.get("top_identifiers"):
                st.dataframe(
                    pd.DataFrame(feat.statistical["top_identifiers"]), use_container_width=True, hide_index=True
                )

    with st.expander("Read-Only Source Code Preview"):
        if parsed.source_code:
            preview_lines = parsed.lines[:400]
            numbered = "\n".join(f"{i:4d} | {line}" for i, line in enumerate(preview_lines, start=1))
            if len(parsed.lines) > 400:
                numbered += f"\n\n... ({len(parsed.lines) - 400} more lines truncated in preview) ..."
            st.code(numbered, language="python")
        else:
            st.caption("No source preview available.")


def _render_export_tab(results: dict[str, Any]) -> None:
    st.subheader("7. Export Analysis Report")
    report_data = results["report_data"]

    json_str = generate_json_report(report_data)
    csv_str = generate_csv_report(report_data)
    txt_str = generate_text_report(report_data)

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            label="Download JSON Report",
            data=json_str.encode("utf-8"),
            file_name="attribution_report.json",
            mime="application/json",
            use_container_width=True,
        )
        st.caption("Complete structured report including all features, signals, and disclaimers.")
    with d2:
        st.download_button(
            label="Download CSV Report",
            data=csv_str.encode("utf-8"),
            file_name="attribution_files.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption("Flat file-wise table ready for Excel, Pandas, or further statistical analysis.")
    with d3:
        st.download_button(
            label="Download Text Summary",
            data=txt_str.encode("utf-8"),
            file_name="attribution_summary.txt",
            mime="text/plain",
            use_container_width=True,
        )
        st.caption("Readable summary suitable for documentation or sharing.")

    st.markdown("#### Save Bundle Locally")
    if st.button("Save JSON + CSV + TXT into ./reports/"):
        saved = save_report_bundle(report_data, REPORTS_DIR)
        st.success(
            "Saved report bundle:\n"
            f"- `{saved['json']}`\n"
            f"- `{saved['csv']}`\n"
            f"- `{saved['txt']}`"
        )

    with st.expander("Preview Text Summary Report"):
        st.text(txt_str)


def main() -> None:
    st.set_page_config(
        page_title="AI Code Attribution Agent",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    if "project_path_input" not in st.session_state:
        st.session_state["project_path_input"] = str(DEMO_PROJECT_DIR) if DEMO_PROJECT_DIR.exists() else ""
    if "analysis_results" not in st.session_state:
        st.session_state["analysis_results"] = None

    ml_model, ml_status = _get_loaded_ml_model()

    # ---- Sidebar: Step 1 (Project Selection) ----
    with st.sidebar:
        st.title("Project Selection")
        st.caption("Select any local Python project folder (read-only analysis, no Git required).")

        col_browse, col_demo = st.columns(2)
        with col_browse:
            if st.button("Browse Folder", use_container_width=True):
                selected, err = pick_folder_dialog(st.session_state.get("project_path_input") or None)
                if selected:
                    st.session_state["project_path_input"] = selected
                elif err:
                    st.warning(err)
        with col_demo:
            if DEMO_PROJECT_DIR.exists() and st.button("Load Demo", use_container_width=True):
                st.session_state["project_path_input"] = str(DEMO_PROJECT_DIR)

        project_path = st.text_input(
            "Local Project Directory Path",
            key="project_path_input",
            placeholder=r"C:\path\to\your\python_project",
        )

        mode_label = st.selectbox(
            "Attribution Engine Mode",
            options=[
                "Auto (ML if trained, else Heuristic)",
                "ML Model Only (RandomForest)",
                "Heuristic Fallback Only",
            ],
            index=0,
        )
        mode_map = {
            "Auto (ML if trained, else Heuristic)": "auto",
            "ML Model Only (RandomForest)": "ml",
            "Heuristic Fallback Only": "heuristic",
        }
        selected_mode = mode_map[mode_label]

        with st.expander("Scan & Analysis Settings"):
            extra_ignores_raw = st.text_input(
                "Extra ignored folders (comma-separated)",
                value="",
                placeholder="e.g. migrations, generated",
            )
            max_files = st.number_input("Max Python files", min_value=10, max_value=10000, value=2000, step=50)
            min_code_lines = st.slider(
                "Min code lines for classification",
                min_value=5,
                max_value=60,
                value=15,
                step=5,
            )
            ml_uncertainty_threshold = st.slider(
                "ML uncertainty threshold (min winning prob)",
                min_value=0.52,
                max_value=0.85,
                value=0.62,
                step=0.02,
            )
            decision_margin = st.slider(
                "Heuristic ambiguity margin (± signal diff)",
                min_value=5.0,
                max_value=35.0,
                value=16.0,
                step=1.0,
            )
            st.caption(f"Always ignores: `{', '.join(sorted(list(DEFAULT_IGNORE_DIRS))[:10])}`, etc.")

        analyse_clicked = st.button("Analyse Project", type="primary", use_container_width=True)

        st.divider()
        if ml_status["is_trained"]:
            m_meta = ml_status.get("metadata", {})
            m_metrics = m_meta.get("metrics", {})
            st.markdown(
                f"**ML Model:** `Trained (v{m_meta.get('model_version', '1.0.0')})`\n\n"
                f"**Dataset:** `{m_meta.get('total_training_feature_rows', 0):,}` samples "
                f"(H={m_meta.get('human_samples', 0):,}, AI={m_meta.get('ai_samples', 0):,})\n\n"
                f"**Held-out F1 (AI):** `{m_metrics.get('f1_ai', 0.0):.3f}` | "
                f"**Acc:** `{m_metrics.get('accuracy', 0.0):.3f}`"
            )
        else:
            st.markdown(
                "**ML Model:** `ML model not trained`\n\n"
                "Heuristic fallback active. Run `python train_model.py` to train on `AggressiveBag/VKR_Dataset`."
            )

    # ---- Header ----
    badge_text = (
        f"RandomForest ML Model (v{ml_status['metadata'].get('model_version', '1.0.0')}) · Heuristic Fallback Available · No Git Required"
        if ml_status["is_trained"] and selected_mode != "heuristic"
        else "Heuristic Fallback Mode · Local &amp; Read-Only · No Git Required"
    )
    st.markdown(
        f"""
        <div class="main-header">
            <h1>🔍 AI Code Attribution Agent</h1>
            <p>Static, read-only Python project analysis powered by AST feature extraction, RandomForest ML (VKR_Dataset), and a transparent heuristic fallback.</p>
            <span class="mode-badge">{badge_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if analyse_clicked:
        extra_ignores = [x.strip() for x in extra_ignores_raw.split(",") if x.strip()]
        with st.spinner("Running project scan, AST parsing, feature extraction, and attribution analysis…"):
            res = _run_analysis(
                project_path=project_path,
                extra_ignores=extra_ignores,
                max_files=int(max_files),
                min_code_lines=int(min_code_lines),
                decision_margin=float(decision_margin),
                analysis_mode=selected_mode,
                ml_uncertainty_threshold=float(ml_uncertainty_threshold),
                ml_model=ml_model,
            )
        st.session_state["analysis_results"] = res

    results = st.session_state.get("analysis_results")
    if results is None:
        _render_ml_status_panel(ml_status, expanded=True)
        st.info(
            "Enter a local Python project directory path in the sidebar (or click **Load Demo**), "
            "then press **Analyse Project** to generate an attribution report."
        )
        intro_disc = ML_METHODOLOGY_DISCLAIMER if ml_status["is_trained"] else METHODOLOGY_DISCLAIMER
        st.markdown(
            f'<div class="disclaimer-box"><strong>⚠️ Before You Start:</strong> {intro_disc}</div>',
            unsafe_allow_html=True,
        )
        return

    if not results.get("ok"):
        for err in results.get("errors", ["Unknown error occurred."]):
            st.error(err)
        scan = results.get("scan_result")
        if scan and scan.ignored_dirs_encountered:
            st.caption(f"Ignored directories seen: `{', '.join(scan.ignored_dirs_encountered)}`")
        return

    df = _build_files_dataframe(results)

    t1, t2, t3, t4, t5, t6, t7 = st.tabs(
        [
            "1. Overview",
            "2. Attribution Summary",
            "3. File-wise Analysis",
            "4. Code Features",
            "5. Visual Charts",
            "6. Detailed Evidence",
            "7. Export Report",
        ]
    )

    with t1:
        _render_overview_tab(results)
    with t2:
        _render_attribution_summary_tab(results)
    with t3:
        _render_file_analysis_tab(df)
    with t4:
        _render_features_tab(results)
    with t5:
        _render_charts_tab(results, df)
    with t6:
        _render_evidence_tab(results)
    with t7:
        _render_export_tab(results)


if __name__ == "__main__":
    main()
