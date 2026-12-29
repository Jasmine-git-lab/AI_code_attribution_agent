"""Reproducible CLI script to train and evaluate the RandomForest attribution model.

Usage:
    python train_model.py                               # Train on full VKR_Dataset
    python train_model.py --max-groups 2000             # Train on 2,000 question_id groups
    python train_model.py --csv path/to/custom.csv      # Train on a local labelled CSV
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd

from analyzer.dataset_loader import (
    DEFAULT_DATASET_SUMMARY_JSON,
    DEFAULT_PROCESSED_PARQUET,
    load_csv_dataset,
    load_vkr_dataset,
    save_processed_dataset,
)
from analyzer.ml_model import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    extract_features_from_dataframe,
    train_random_forest_model,
)

DEFAULT_FEATURES_PARQUET = Path("dataset/processed/vkr_features.parquet")


def _sample_by_question_id(df: pd.DataFrame, max_groups: int, seed: int = 42) -> pd.DataFrame:
    """Subsample whole `question_id` groups so paired Human/AI solutions stay together."""
    if max_groups <= 0 or "question_id" not in df.columns:
        return df
    unique_qids = df["question_id"].astype(str).unique()
    if len(unique_qids) <= max_groups:
        return df
    rng = pd.Series(unique_qids).sample(n=max_groups, random_state=seed)
    chosen = set(rng.tolist())
    return df[df["question_id"].astype(str).isin(chosen)].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RandomForest AI Code Attribution model.")
    parser.add_argument("--csv", type=str, default=None, help="Path to local labelled CSV dataset.")
    parser.add_argument("--force-download", action="store_true", help="Re-download VKR_Dataset from HF Hub.")
    parser.add_argument(
        "--max-groups",
        type=int,
        default=0,
        help="Optional cap on unique question_id groups (0 = use all groups).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="Parallel worker processes for feature extraction.",
    )
    parser.add_argument("--n-estimators", type=int, default=300, help="Number of trees in RandomForest.")
    parser.add_argument("--max-depth", type=int, default=24, help="Maximum tree depth.")
    parser.add_argument("--cv-folds", type=int, default=5, help="GroupKFold/StratifiedKFold splits.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Held-out test group ratio.")
    parser.add_argument("--model-out", type=str, default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--metadata-out", type=str, default=str(DEFAULT_METADATA_PATH))
    parser.add_argument("--features-cache", type=str, default=str(DEFAULT_FEATURES_PARQUET))
    parser.add_argument("--skip-cache", action="store_true", help="Re-extract features even if cache exists.")
    args = parser.parse_args()

    t_start = time.time()
    if args.csv:
        print(f"[1/4] Loading local CSV dataset: {args.csv}")
        clean_df, load_report = load_csv_dataset(args.csv)
        features_cache_path = None
    else:
        print("[1/4] Loading AggressiveBag/VKR_Dataset...")
        clean_df, load_report = load_vkr_dataset(force_download=args.force_download)
        if args.max_groups > 0:
            clean_df = _sample_by_question_id(clean_df, args.max_groups)
            print(f"      Subsampled to {args.max_groups} complete question_id groups ({len(clean_df)} rows).")
        out_pq, out_sum = save_processed_dataset(
            clean_df,
            load_report,
            output_parquet=DEFAULT_PROCESSED_PARQUET,
            summary_json=DEFAULT_DATASET_SUMMARY_JSON,
        )
        print(f"      Saved processed dataset: {out_pq}")
        print(f"      Saved dataset summary  : {out_sum}")
        features_cache_path = Path(args.features_cache)

    print(
        f"      Raw rows: {load_report.raw_rows} | Cleaned rows: {load_report.final_rows} "
        f"| Human: {load_report.human_count} | AI: {load_report.ai_count} "
        f"| Unique question_ids: {load_report.unique_question_ids}"
    )
    print(
        f"      Dropped -> empty: {load_report.dropped_missing_or_empty}, "
        f"invalid_label: {load_report.dropped_invalid_labels}, "
        f"too_large: {load_report.dropped_too_large}, "
        f"too_short: {load_report.dropped_too_short}, "
        f"conflicting_dup: {load_report.dropped_conflicting_duplicates}, "
        f"exact_dup: {load_report.dropped_exact_duplicates}"
    )

    # Step 2: Feature extraction using existing feature_extractor.py
    if (
        features_cache_path is not None
        and features_cache_path.exists()
        and not args.skip_cache
        and args.max_groups == 0
    ):
        print(f"[2/4] Loading cached extracted features: {features_cache_path}")
        features_df = pd.read_parquet(features_cache_path)
        skipped_parse = max(0, len(clean_df) - len(features_df))
    else:
        print(
            f"[2/4] Extracting features via feature_extractor.py for {len(clean_df)} rows "
            f"(workers={args.workers})..."
        )
        t_feat = time.time()

        def _prog(done: int, total: int) -> None:
            elapsed = time.time() - t_feat
            rate = done / elapsed if elapsed > 0 else 0
            print(f"      Progress: {done}/{total} ({rate:.1f} rows/s)")

        features_df, skipped_parse = extract_features_from_dataframe(
            clean_df,
            max_workers=args.workers,
            progress_callback=_prog,
        )
        print(
            f"      Extracted {len(features_df)} valid feature rows "
            f"(skipped {skipped_parse} unparseable/syntax-error rows) in {time.time() - t_feat:.1f}s."
        )
        if features_cache_path is not None and args.max_groups == 0:
            features_cache_path.parent.mkdir(parents=True, exist_ok=True)
            features_df.to_parquet(features_cache_path, index=False)
            print(f"      Saved feature cache: {features_cache_path}")

    audit = load_report.to_dict()
    audit["skipped_unparseable_during_feature_extraction"] = skipped_parse
    audit["subsampled_max_groups"] = args.max_groups
    audit["used_feature_rows"] = int(len(features_df))

    # Step 3: Train & evaluate RandomForest with question_id GroupShuffleSplit + GroupKFold
    print("[3/4] Training & evaluating RandomForestClassifier...")
    model = train_random_forest_model(
        features_df=features_df,
        dataset_source=load_report.source_name,
        dataset_audit=audit,
        test_size=args.test_size,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        cv_folds=args.cv_folds,
    )

    # Step 4: Persist model & metadata
    print("[4/4] Saving trained model bundle via joblib...")
    m_path, meta_path = model.save(args.model_out, args.metadata_out)
    meta = model.metadata
    metrics = meta["metrics"]
    cv = meta["cross_validation"]

    print("\n=== TRAINING COMPLETE ===")
    print(f"Model saved    : {m_path} ({m_path.stat().st_size / 1024:.1f} KB)")
    print(f"Metadata saved : {meta_path}")
    print(f"Split strategy : {meta['split_strategy']}")
    print(f"Leakage checks : {meta['leakage_checks']}")
    print(
        f"Train / Test   : {meta['train_samples']} / {meta['test_samples']} rows "
        f"({meta['train_question_ids']} / {meta['test_question_ids']} question_ids)"
    )
    print(
        f"Test Accuracy  : {metrics['accuracy']:.4f} | Precision (AI): {metrics['precision_ai']:.4f} | "
        f"Recall (AI): {metrics['recall_ai']:.4f} | F1 (AI): {metrics['f1_ai']:.4f} | "
        f"ROC-AUC: {metrics['roc_auc']}"
    )
    print(f"Confusion Mat  : {metrics['confusion_matrix']}  (rows=true [H,AI], cols=pred [H,AI])")
    if cv.get("performed"):
        print(
            f"CV ({cv['folds']}-fold)   : F1={cv['f1_mean']:.4f} ± {cv['f1_std']:.4f}, "
            f"Acc={cv['accuracy_mean']:.4f} ± {cv['accuracy_std']:.4f}"
        )
    print("Top 10 Features:")
    for item in meta["top_features"][:10]:
        print(f"  - {item['feature']}: {item['importance']:.4f}")
    print(f"Total elapsed  : {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
