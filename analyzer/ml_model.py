"""Machine Learning attribution pipeline using scikit-learn RandomForestClassifier.

Key integrity guarantees:
- Reuses `analyzer.code_parser.parse_python_source` and
  `analyzer.feature_extractor.extract_file_features` identically for BOTH
  training and live prediction.
- Splits by `question_id` (`GroupShuffleSplit` + `GroupKFold`) when available to
  prevent same-problem data leakage, and verifies zero code-hash overlap.
- Never fabricates dataset entries, training results, or accuracy metrics.
- Clearly marks domain limitations (single-snippet datasets vs full projects).
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from analyzer.code_parser import parse_python_source
from analyzer.feature_extractor import FileFeatures, extract_file_features

MODEL_VERSION = "1.0.0"
DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_MODEL_PATH = DEFAULT_MODELS_DIR / "rf_attribution_model.joblib"
DEFAULT_METADATA_PATH = DEFAULT_MODELS_DIR / "model_metadata.json"

# Canonical ordered list of numerical features reused identically during training & inference.
# Strictly excludes paths, names, and categorical text labels.
ML_FEATURE_COLUMNS: tuple[str, ...] = (
    # A. Structural features
    "total_lines",
    "code_lines",
    "blank_lines",
    "num_functions",
    "num_async_functions",
    "num_methods",
    "num_classes",
    "avg_function_length",
    "max_function_length",
    "min_function_length",
    "std_function_length",
    "num_loops",
    "num_conditionals",
    "max_nesting_depth",
    "avg_nesting_depth",
    "num_imports",
    "num_imported_names",
    "num_return_statements",
    "num_try_except",
    "num_comprehensions",
    "num_lambdas",
    "num_assertions",
    "num_raises",
    "num_with_blocks",
    "num_annotated_assigns",
    "num_type_annotated_functions",
    "type_annotation_ratio",
    # B. Documentation features
    "has_module_docstring",
    "docstring_count",
    "docstring_lines",
    "docstring_frequency",
    "avg_docstring_length_words",
    "avg_docstring_length_chars",
    "structured_docstring_count",
    "structured_docstring_ratio",
    "documentation_consistency",
    "comment_line_count",
    "inline_comment_count",
    "total_comment_count",
    "comment_to_code_ratio",
    "avg_comment_length_words",
    "explanatory_comment_ratio",
    "todo_fixme_count",
    # C. Naming & formatting features
    "avg_variable_name_length",
    "avg_identifier_length",
    "short_var_ratio",
    "function_naming_consistency",
    "class_naming_consistency",
    "formatting_consistency",
    "indent_consistency",
    "dominant_indent_step",
    "trailing_whitespace_ratio",
    "max_line_length",
    "avg_line_length",
    "lines_over_79_ratio",
    "lines_over_100_ratio",
    "quote_style_consistency",
    "blank_line_ratio",
    # D. Complexity & repetition features
    "cyclomatic_complexity_total",
    "avg_cyclomatic_complexity",
    "max_cyclomatic_complexity",
    "maintainability_index",
    "code_repetition_ratio",
    "duplicate_line_count",
    "structural_similarity_avg",
    "structural_similarity_max",
    # E. Statistical features
    "total_tokens",
    "unique_tokens",
    "token_diversity",
    "token_entropy",
    "token_kind_entropy",
    "identifier_count",
    "unique_identifier_count",
    "identifier_diversity",
    "keyword_ratio",
    "operator_ratio",
    "literal_ratio",
    "function_length_cv",
)

DATASET_DOMAIN_LIMITATION = (
    "This model was trained on individual Python code snippets (competitive programming / Q&A "
    "solutions from AggressiveBag/VKR_Dataset), whereas this application analyses complete, "
    "multi-file software projects. Differences in code style, project conventions, docstrings, "
    "imports, and formatters (Black/Ruff) can cause significant domain shift. Treat model "
    "probabilities as statistical estimates, NOT guaranteed authorship percentages."
)


def features_to_vector_dict(file_features: FileFeatures) -> dict[str, float]:
    """Convert a FileFeatures object into the exact canonical numeric feature dict."""
    flat = file_features.to_flat_dict()
    row: dict[str, float] = {}
    for col in ML_FEATURE_COLUMNS:
        val = flat.get(col)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            row[col] = float("nan")
        elif isinstance(val, bool):
            row[col] = 1.0 if val else 0.0
        else:
            try:
                row[col] = float(val)
            except (TypeError, ValueError):
                row[col] = float("nan")
    return row


def _extract_single_code_row(item: tuple[str, str]) -> Optional[dict[str, float]]:
    """Top-level worker function for multiprocessing feature extraction."""
    sample_id, code = item
    try:
        parsed = parse_python_source(code, virtual_path=f"{sample_id}.py", relative_path=f"{sample_id}.py")
        if not parsed.ast_parsed or parsed.read_error:
            return None
        feats = extract_file_features(parsed)
        return features_to_vector_dict(feats)
    except Exception:
        return None


def extract_features_from_dataframe(
    df: pd.DataFrame,
    max_workers: int = 1,
    chunksize: int = 100,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[pd.DataFrame, int]:
    """Extract canonical ML features from every valid Python sample in `df`.

    Returns `(features_df, skipped_syntax_or_error_count)`.
    `features_df` retains `id`, `question_id`, `label`, `code_hash`, and all `ML_FEATURE_COLUMNS`.
    """
    items = [(str(row_id), str(code)) for row_id, code in zip(df["id"], df["code"])]
    total = len(items)
    rows_out: list[dict[str, Any]] = []
    skipped = 0

    if max_workers and max_workers > 1 and total >= 50:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            for idx, feat_dict in enumerate(executor.map(_extract_single_code_row, items, chunksize=chunksize), start=1):
                if feat_dict is None:
                    skipped += 1
                else:
                    feat_dict["id"] = df["id"].iloc[idx - 1]
                    feat_dict["question_id"] = df["question_id"].iloc[idx - 1]
                    feat_dict["label"] = int(df["label"].iloc[idx - 1])
                    feat_dict["code_hash"] = df["code_hash"].iloc[idx - 1]
                    rows_out.append(feat_dict)
                if progress_callback and (idx % 1000 == 0 or idx == total):
                    progress_callback(idx, total)
    else:
        for idx, item in enumerate(items, start=1):
            feat_dict = _extract_single_code_row(item)
            if feat_dict is None:
                skipped += 1
            else:
                feat_dict["id"] = df["id"].iloc[idx - 1]
                feat_dict["question_id"] = df["question_id"].iloc[idx - 1]
                feat_dict["label"] = int(df["label"].iloc[idx - 1])
                feat_dict["code_hash"] = df["code_hash"].iloc[idx - 1]
                rows_out.append(feat_dict)
            if progress_callback and (idx % 500 == 0 or idx == total):
                progress_callback(idx, total)

    if not rows_out:
        raise ValueError("No valid parseable Python samples remained after AST feature extraction.")

    ordered_cols = ["id", "question_id", "label", "code_hash"] + list(ML_FEATURE_COLUMNS)
    return pd.DataFrame(rows_out)[ordered_cols], skipped


@dataclass
class MLPrediction:
    """Single-file prediction produced by the trained RandomForest pipeline."""

    predicted_class: str  # "ai" | "human" | "uncertain"
    human_probability: float  # 0.0 to 1.0
    ai_probability: float  # 0.0 to 1.0
    model_confidence: float  # max(p_human, p_ai)
    uncertainty_margin: float  # abs(p_ai - p_human)
    is_uncertain: bool
    uncertainty_reason: str
    top_contributing_features: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_class": self.predicted_class,
            "human_probability": round(self.human_probability, 4),
            "ai_probability": round(self.ai_probability, 4),
            "model_confidence": round(self.model_confidence, 4),
            "uncertainty_margin": round(self.uncertainty_margin, 4),
            "is_uncertain": self.is_uncertain,
            "uncertainty_reason": self.uncertainty_reason,
            "top_contributing_features": self.top_contributing_features,
        }


class MLAttributionModel:
    """Wrapper around a saved scikit-learn Pipeline + metadata + feature stats."""

    def __init__(
        self,
        pipeline: Pipeline,
        metadata: dict[str, Any],
        feature_columns: list[str],
        feature_stats: dict[str, dict[str, float]],
        feature_importances: list[dict[str, Any]],
    ) -> None:
        self.pipeline = pipeline
        self.metadata = metadata
        self.feature_columns = feature_columns
        self.feature_stats = feature_stats
        self.feature_importances = feature_importances

    def predict_file(
        self,
        file_features: FileFeatures,
        uncertainty_threshold: float = 0.62,
    ) -> MLPrediction:
        """Predict AI vs Human class probabilities with an uncertainty band.

        `uncertainty_threshold` is the minimum winning probability required to
        emit a directional prediction (default `0.62`, i.e., if p_ai is between
        0.38 and 0.62 the prediction is reported as `uncertain`).
        """
        vec = features_to_vector_dict(file_features)
        X = pd.DataFrame([[vec[col] for col in self.feature_columns]], columns=self.feature_columns)

        proba = self.pipeline.predict_proba(X)[0]
        classes = list(self.pipeline.classes_)
        p_human = float(proba[classes.index(0)]) if 0 in classes else 0.0
        p_ai = float(proba[classes.index(1)]) if 1 in classes else 0.0

        conf = max(p_human, p_ai)
        margin = abs(p_ai - p_human)

        # Per-file important contributing features:
        # combine global RF feature importance with how far this file's value
        # sits relative to the training class medians (human vs AI median).
        contributions: list[dict[str, Any]] = []
        for item in self.feature_importances[:18]:
            fname = item["feature"]
            imp = float(item["importance"])
            if imp <= 0:
                continue
            val = vec.get(fname, float("nan"))
            stats = self.feature_stats.get(fname, {})
            h_med = stats.get("human_median")
            a_med = stats.get("ai_median")
            std = stats.get("std", 1.0) or 1.0
            closer_to = "neutral"
            if not (isinstance(val, float) and math.isnan(val)) and h_med is not None and a_med is not None:
                d_h = abs(val - h_med) / std
                d_a = abs(val - a_med) / std
                if d_a + 0.08 < d_h:
                    closer_to = "ai_like"
                elif d_h + 0.08 < d_a:
                    closer_to = "human_like"
            contributions.append(
                {
                    "feature": fname,
                    "value": None if (isinstance(val, float) and math.isnan(val)) else round(val, 3),
                    "global_importance": round(imp, 4),
                    "human_median": None if h_med is None else round(h_med, 3),
                    "ai_median": None if a_med is None else round(a_med, 3),
                    "closer_to": closer_to,
                }
            )
        contributions.sort(key=lambda c: c["global_importance"], reverse=True)

        if conf < uncertainty_threshold:
            return MLPrediction(
                predicted_class="uncertain",
                human_probability=p_human,
                ai_probability=p_ai,
                model_confidence=conf,
                uncertainty_margin=margin,
                is_uncertain=True,
                uncertainty_reason=(
                    f"Model probability ({conf:.2f}) falls below the uncertainty threshold "
                    f"({uncertainty_threshold:.2f})."
                ),
                top_contributing_features=contributions[:8],
            )

        pred_cls = "ai" if p_ai >= p_human else "human"
        return MLPrediction(
            predicted_class=pred_cls,
            human_probability=p_human,
            ai_probability=p_ai,
            model_confidence=conf,
            uncertainty_margin=margin,
            is_uncertain=False,
            uncertainty_reason="",
            top_contributing_features=contributions[:8],
        )

    def save(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        metadata_path: str | Path = DEFAULT_METADATA_PATH,
    ) -> tuple[Path, Path]:
        """Persist trained pipeline bundle and JSON metadata sidecar via joblib."""
        m_path = Path(model_path)
        meta_path = Path(metadata_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.parent.mkdir(parents=True, exist_ok=True)

        bundle = {
            "pipeline": self.pipeline,
            "metadata": self.metadata,
            "feature_columns": self.feature_columns,
            "feature_stats": self.feature_stats,
            "feature_importances": self.feature_importances,
        }
        joblib.dump(bundle, m_path, compress=3)
        meta_path.write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")
        return m_path, meta_path

    @classmethod
    def load(cls, model_path: str | Path = DEFAULT_MODEL_PATH) -> Optional["MLAttributionModel"]:
        """Load a saved ML attribution model bundle, or return None if absent/invalid."""
        m_path = Path(model_path)
        if not m_path.exists() or not m_path.is_file():
            return None
        bundle = joblib.load(m_path)
        if not isinstance(bundle, dict) or "pipeline" not in bundle or "feature_columns" not in bundle:
            return None
        return cls(
            pipeline=bundle["pipeline"],
            metadata=bundle.get("metadata", {}),
            feature_columns=list(bundle["feature_columns"]),
            feature_stats=bundle.get("feature_stats", {}),
            feature_importances=list(bundle.get("feature_importances", [])),
        )


def train_random_forest_model(
    features_df: pd.DataFrame,
    dataset_source: str,
    dataset_audit: Optional[dict[str, Any]] = None,
    test_size: float = 0.2,
    n_estimators: int = 300,
    max_depth: Optional[int] = 24,
    min_samples_leaf: int = 2,
    cv_folds: int = 5,
    random_state: int = 42,
    feature_columns: Optional[list[str]] = None,
) -> MLAttributionModel:
    """Train and rigorously evaluate a RandomForestClassifier pipeline.

    - Uses `GroupShuffleSplit` and `GroupKFold` by `question_id` whenever valid
      `question_id` groups exist (>= 5 unique groups).
    - Falls back to stratified splitting ONLY when `question_id` is absent.
    - Explicitly verifies zero `question_id` overlap and zero `code_hash` overlap
      between train and test splits.
    """
    feat_cols = list(feature_columns or ML_FEATURE_COLUMNS)
    missing = [c for c in feat_cols + ["label"] if c not in features_df.columns]
    if missing:
        raise ValueError(f"Training feature table missing required column(s): {missing}")

    if len(features_df) < 12:
        raise ValueError(f"Too few training samples ({len(features_df)}). At least 12 valid samples are required.")

    work = features_df.copy().reset_index(drop=True)
    y = work["label"].astype(int).to_numpy()
    if len(set(y.tolist())) < 2:
        raise ValueError("Training data must include both classes (0 = Human, 1 = AI).")

    X = work[feat_cols]

    # Decide leakage-free splitting strategy
    has_valid_groups = (
        "question_id" in work.columns
        and work["question_id"].astype(str).str.strip().ne("").all()
        and work["question_id"].nunique() >= 5
    )

    if has_valid_groups:
        groups = work["question_id"].astype(str).to_numpy()
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(gss.split(X, y, groups))
        split_strategy = "GroupShuffleSplit (by question_id)"

        # Strict leakage assertion
        train_qids = set(groups[train_idx])
        test_qids = set(groups[test_idx])
        assert train_qids.isdisjoint(test_qids), "DATA LEAKAGE: question_id overlaps between train and test!"
    else:
        indices = np.arange(len(work))
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
        groups = None
        split_strategy = "StratifiedShuffleSplit (no question_id available)"

    # Verify zero exact code overlap if code_hash exists
    if "code_hash" in work.columns:
        train_hashes = set(work["code_hash"].iloc[train_idx])
        test_hashes = set(work["code_hash"].iloc[test_idx])
        overlap = train_hashes & test_hashes
        assert not overlap, f"DATA LEAKAGE: {len(overlap)} duplicate code hash(es) span train and test!"

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )

    # Cross-validation on training split only (prevents peeking at held-out test!)
    cv_summary: dict[str, Any] = {"performed": False, "strategy": "none", "folds": 0}
    if has_valid_groups and groups is not None:
        train_groups = groups[train_idx]
        n_groups = len(set(train_groups))
        eff_folds = min(cv_folds, n_groups)
        if eff_folds >= 3:
            gkf = GroupKFold(n_splits=eff_folds)
            f1_scores, acc_scores, prec_scores, rec_scores = [], [], [], []
            for tr_i, val_i in gkf.split(X_train, y_train, train_groups):
                cv_pipe = Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "classifier",
                            RandomForestClassifier(
                                n_estimators=min(150, n_estimators),
                                max_depth=max_depth,
                                min_samples_leaf=min_samples_leaf,
                                class_weight="balanced",
                                n_jobs=-1,
                                random_state=random_state,
                            ),
                        ),
                    ]
                )
                cv_pipe.fit(X_train.iloc[tr_i], y_train[tr_i])
                val_preds = cv_pipe.predict(X_train.iloc[val_i])
                f1_scores.append(float(f1_score(y_train[val_i], val_preds, zero_division=0)))
                acc_scores.append(float(accuracy_score(y_train[val_i], val_preds)))
                prec_scores.append(float(precision_score(y_train[val_i], val_preds, zero_division=0)))
                rec_scores.append(float(recall_score(y_train[val_i], val_preds, zero_division=0)))
            cv_summary = {
                "performed": True,
                "strategy": f"GroupKFold (by question_id, {eff_folds} folds on train split)",
                "folds": eff_folds,
                "f1_mean": round(float(np.mean(f1_scores)), 4),
                "f1_std": round(float(np.std(f1_scores)), 4),
                "accuracy_mean": round(float(np.mean(acc_scores)), 4),
                "accuracy_std": round(float(np.std(acc_scores)), 4),
                "precision_mean": round(float(np.mean(prec_scores)), 4),
                "recall_mean": round(float(np.mean(rec_scores)), 4),
            }
    elif len(y_train) >= 12:
        min_cls = int(min(np.sum(y_train == 0), np.sum(y_train == 1)))
        eff_folds = min(cv_folds, min_cls)
        if eff_folds >= 3:
            skf = StratifiedKFold(n_splits=eff_folds, shuffle=True, random_state=random_state)
            f1_scores, acc_scores = [], []
            for tr_i, val_i in skf.split(X_train, y_train):
                cv_pipe = Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "classifier",
                            RandomForestClassifier(
                                n_estimators=min(150, n_estimators),
                                max_depth=max_depth,
                                min_samples_leaf=min_samples_leaf,
                                class_weight="balanced",
                                n_jobs=-1,
                                random_state=random_state,
                            ),
                        ),
                    ]
                )
                cv_pipe.fit(X_train.iloc[tr_i], y_train[tr_i])
                val_preds = cv_pipe.predict(X_train.iloc[val_i])
                f1_scores.append(float(f1_score(y_train[val_i], val_preds, zero_division=0)))
                acc_scores.append(float(accuracy_score(y_train[val_i], val_preds)))
            cv_summary = {
                "performed": True,
                "strategy": f"StratifiedKFold ({eff_folds} folds on train split)",
                "folds": eff_folds,
                "f1_mean": round(float(np.mean(f1_scores)), 4),
                "f1_std": round(float(np.std(f1_scores)), 4),
                "accuracy_mean": round(float(np.mean(acc_scores)), 4),
                "accuracy_std": round(float(np.std(acc_scores)), 4),
            }

    # Fit final pipeline on full training split
    pipeline.fit(X_train, y_train)

    # Evaluate strictly on held-out test split
    test_preds = pipeline.predict(X_test)
    test_proba = pipeline.predict_proba(X_test)
    classes = list(pipeline.classes_)
    ai_proba = test_proba[:, classes.index(1)] if 1 in classes else np.zeros(len(X_test))

    roc_auc: Optional[float] = None
    if len(set(y_test.tolist())) == 2:
        roc_auc = round(float(roc_auc_score(y_test, ai_proba)), 4)

    cm = confusion_matrix(y_test, test_preds, labels=[0, 1]).tolist()
    cls_rep = classification_report(
        y_test,
        test_preds,
        labels=[0, 1],
        target_names=["Human (0)", "AI (1)"],
        output_dict=True,
        zero_division=0,
    )

    # Feature importances
    rf_clf: RandomForestClassifier = pipeline.named_steps["classifier"]
    importances = [
        {"feature": col, "importance": round(float(imp), 5)}
        for col, imp in zip(feat_cols, rf_clf.feature_importances_)
    ]
    importances.sort(key=lambda item: item["importance"], reverse=True)

    # Training-set per-feature stats for honest per-file explanation
    feature_stats: dict[str, dict[str, float]] = {}
    human_mask = y_train == 0
    ai_mask = y_train == 1
    for col in feat_cols:
        series = X_train[col]
        h_vals = series[human_mask].dropna()
        a_vals = series[ai_mask].dropna()
        all_vals = series.dropna()
        feature_stats[col] = {
            "overall_median": float(all_vals.median()) if not all_vals.empty else 0.0,
            "std": float(all_vals.std()) if len(all_vals) > 1 and float(all_vals.std()) > 0 else 1.0,
            "human_median": float(h_vals.median()) if not h_vals.empty else 0.0,
            "ai_median": float(a_vals.median()) if not a_vals.empty else 0.0,
        }

    metadata: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "model_type": "RandomForestClassifier (SimpleImputer + RF Pipeline)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_source": dataset_source,
        "dataset_audit": dataset_audit or {},
        "total_training_feature_rows": int(len(work)),
        "human_samples": int(np.sum(y == 0)),
        "ai_samples": int(np.sum(y == 1)),
        "train_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "train_question_ids": int(len(set(groups[train_idx]))) if has_valid_groups and groups is not None else 0,
        "test_question_ids": int(len(set(groups[test_idx]))) if has_valid_groups and groups is not None else 0,
        "split_strategy": split_strategy,
        "leakage_checks": {
            "question_id_disjoint": bool(has_valid_groups),
            "code_hash_disjoint": ("code_hash" in work.columns),
        },
        "hyperparameters": {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "class_weight": "balanced",
            "random_state": random_state,
        },
        "num_features": len(feat_cols),
        "feature_columns": feat_cols,
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
            "precision_ai": round(float(precision_score(y_test, test_preds, pos_label=1, zero_division=0)), 4),
            "recall_ai": round(float(recall_score(y_test, test_preds, pos_label=1, zero_division=0)), 4),
            "f1_ai": round(float(f1_score(y_test, test_preds, pos_label=1, zero_division=0)), 4),
            "precision_macro": round(float(precision_score(y_test, test_preds, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(y_test, test_preds, average="macro", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_test, test_preds, average="macro", zero_division=0)), 4),
            "roc_auc": roc_auc,
            "confusion_matrix": cm,
            "classification_report": cls_rep,
        },
        "cross_validation": cv_summary,
        "top_features": importances[:20],
        "domain_limitation": DATASET_DOMAIN_LIMITATION,
    }

    return MLAttributionModel(
        pipeline=pipeline,
        metadata=metadata,
        feature_columns=feat_cols,
        feature_stats=feature_stats,
        feature_importances=importances,
    )


def get_model_status(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
) -> dict[str, Any]:
    """Return honest ML model training status & metadata for dashboard/reporting."""
    m_path = Path(model_path)
    meta_path = Path(metadata_path)
    if not m_path.exists():
        return {
            "is_trained": False,
            "status_label": "ML model not trained",
            "model_path": str(m_path),
            "metadata": {},
        }

    meta: dict[str, Any] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    if not meta:
        loaded = MLAttributionModel.load(m_path)
        if loaded is None:
            return {
                "is_trained": False,
                "status_label": "ML model file invalid or unreadable",
                "model_path": str(m_path),
                "metadata": {},
            }
        meta = loaded.metadata

    return {
        "is_trained": True,
        "status_label": "ML model trained & loaded",
        "model_path": str(m_path),
        "metadata": meta,
    }
