"""Dataset loader, validator, and deduplicator for AI Code Attribution Agent.

Supports:
- Hugging Face `AggressiveBag/VKR_Dataset` (columns: id, question_id, language, code, label)
- Local CSV datasets containing at least `code` and `label` (0 = Human, 1 = AI),
  with optional `question_id` and `id` columns.

Never fabricates training data or labels.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pandas as pd

DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"
DEFAULT_RAW_PARQUET = DEFAULT_DATASET_DIR / "raw" / "vkr_train.parquet"
DEFAULT_PROCESSED_PARQUET = DEFAULT_DATASET_DIR / "processed" / "vkr_processed.parquet"
DEFAULT_DATASET_SUMMARY_JSON = DEFAULT_DATASET_DIR / "processed" / "dataset_summary.json"
DEFAULT_HF_DATASET_NAME = "AggressiveBag/VKR_Dataset"


@dataclass
class DatasetLoadReport:
    """Audit metadata describing raw counts, cleaning steps, and class balance."""

    source_name: str
    raw_rows: int
    dropped_missing_or_empty: int
    dropped_invalid_labels: int
    dropped_too_large: int
    dropped_too_short: int
    dropped_conflicting_duplicates: int
    dropped_exact_duplicates: int
    final_rows: int
    human_count: int
    ai_count: int
    has_question_id: bool
    unique_question_ids: int
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "raw_rows": self.raw_rows,
            "dropped_missing_or_empty": self.dropped_missing_or_empty,
            "dropped_invalid_labels": self.dropped_invalid_labels,
            "dropped_too_large": self.dropped_too_large,
            "dropped_too_short": self.dropped_too_short,
            "dropped_conflicting_duplicates": self.dropped_conflicting_duplicates,
            "dropped_exact_duplicates": self.dropped_exact_duplicates,
            "final_rows": self.final_rows,
            "human_count": self.human_count,
            "ai_count": self.ai_count,
            "has_question_id": self.has_question_id,
            "unique_question_ids": self.unique_question_ids,
            "warnings": self.warnings,
        }


def _hash_code(code: str) -> str:
    """Return SHA-256 hash of normalized line-ending Python code for deduplication."""
    normalized = code.replace("\r\n", "\n").replace("\r", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8", errors="replace")).hexdigest()


def validate_and_clean_dataframe(
    df: pd.DataFrame,
    source_name: str,
    min_code_chars: int = 20,
    max_code_chars: int = 30000,
) -> tuple[pd.DataFrame, DatasetLoadReport]:
    """Validate required schema, remove bad/duplicate rows, and compute audit stats.

    Raises ValueError if required columns (`code`, `label`) are missing or if no
    valid binary-labelled rows remain after cleaning.
    """
    if df is None or df.empty:
        raise ValueError(f"Dataset '{source_name}' is empty.")

    missing_cols = [c for c in ("code", "label") if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset '{source_name}' is missing required column(s): {missing_cols}. "
            f"Found columns: {list(df.columns)}"
        )

    raw_rows = len(df)
    work = df.copy()
    warnings: list[str] = []

    # Optional language filter when column exists
    if "language" in work.columns:
        non_py = work["language"].astype(str).str.lower() != "python"
        if non_py.any():
            warnings.append(f"Filtered out {int(non_py.sum())} non-Python row(s).")
            work = work[~non_py].copy()

    # Clean code column
    null_code_mask = work["code"].isna()
    work = work[~null_code_mask].copy()
    work["code"] = work["code"].astype(str)
    empty_code_mask = work["code"].str.strip() == ""
    dropped_missing_or_empty = int(null_code_mask.sum() + empty_code_mask.sum())
    work = work[~empty_code_mask].copy()

    # Strict binary label validation (0 = Human, 1 = AI)
    numeric_labels = pd.to_numeric(work["label"], errors="coerce")
    valid_label_mask = numeric_labels.isin([0, 1]) & numeric_labels.notna()
    dropped_invalid_labels = int((~valid_label_mask).sum())
    work = work[valid_label_mask].copy()
    work["label"] = numeric_labels[valid_label_mask].astype(int)

    if work.empty:
        raise ValueError(
            f"Dataset '{source_name}' has no valid rows with binary label (0 or 1) and non-empty Python code."
        )

    # Filter extreme length outliers to prevent parser hangs
    char_lens = work["code"].str.len()
    too_large_mask = char_lens > max_code_chars
    dropped_too_large = int(too_large_mask.sum())
    if dropped_too_large:
        warnings.append(f"Dropped {dropped_too_large} outlier sample(s) exceeding {max_code_chars} characters.")
    work = work[~too_large_mask].copy()

    too_short_mask = work["code"].str.strip().str.len() < min_code_chars
    dropped_too_short = int(too_short_mask.sum())
    if dropped_too_short:
        warnings.append(f"Dropped {dropped_too_short} very short sample(s) under {min_code_chars} characters.")
    work = work[~too_short_mask].copy()

    # Hash normalized code for leakage-free deduplication
    work["code_hash"] = work["code"].map(_hash_code)

    # Drop ALL copies of codes that appear with conflicting labels (both 0 and 1)
    label_nunique = work.groupby("code_hash")["label"].nunique()
    conflicting_hashes = set(label_nunique[label_nunique > 1].index)
    conflicting_mask = work["code_hash"].isin(conflicting_hashes)
    dropped_conflicting = int(conflicting_mask.sum())
    if dropped_conflicting:
        warnings.append(
            f"Removed {dropped_conflicting} row(s) across {len(conflicting_hashes)} code hash(es) with conflicting labels (0 and 1)."
        )
    work = work[~conflicting_mask].copy()

    # Drop exact duplicate code rows (prevents leakage across train/test splits)
    before_dedup = len(work)
    work = work.drop_duplicates(subset=["code_hash"], keep="first").copy()
    dropped_exact_duplicates = before_dedup - len(work)

    # Normalize optional metadata columns
    if "id" not in work.columns:
        work["id"] = [f"sample_{i}" for i in range(len(work))]
    else:
        work["id"] = work["id"].astype(str)

    has_question_id = bool("question_id" in work.columns and work["question_id"].notna().all())
    if has_question_id:
        work["question_id"] = work["question_id"].astype(str)
        unique_qids = int(work["question_id"].nunique())
    else:
        has_question_id = False
        work["question_id"] = ""
        unique_qids = 0
        if "question_id" in df.columns:
            warnings.append("Column 'question_id' contained missing values; group splitting unavailable.")

    work = work[["id", "question_id", "code", "label", "code_hash"]].reset_index(drop=True)

    human_count = int((work["label"] == 0).sum())
    ai_count = int((work["label"] == 1).sum())
    if human_count == 0 or ai_count == 0:
        raise ValueError(
            f"Dataset '{source_name}' must contain both classes (label 0 = Human and label 1 = AI). "
            f"Found Human={human_count}, AI={ai_count}."
        )

    report = DatasetLoadReport(
        source_name=source_name,
        raw_rows=raw_rows,
        dropped_missing_or_empty=dropped_missing_or_empty,
        dropped_invalid_labels=dropped_invalid_labels,
        dropped_too_large=dropped_too_large,
        dropped_too_short=dropped_too_short,
        dropped_conflicting_duplicates=dropped_conflicting,
        dropped_exact_duplicates=dropped_exact_duplicates,
        final_rows=len(work),
        human_count=human_count,
        ai_count=ai_count,
        has_question_id=has_question_id,
        unique_question_ids=unique_qids,
        warnings=warnings,
    )
    return work, report


def load_csv_dataset(
    csv_path: str | Path,
    min_code_chars: int = 20,
    max_code_chars: int = 30000,
) -> tuple[pd.DataFrame, DatasetLoadReport]:
    """Load and strictly validate a local labelled CSV dataset."""
    path = Path(csv_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"CSV dataset file not found: {path}")
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to read CSV dataset '{path}': {exc}") from exc

    return validate_and_clean_dataframe(
        df,
        source_name=path.name,
        min_code_chars=min_code_chars,
        max_code_chars=max_code_chars,
    )


def load_vkr_dataset(
    local_raw_parquet: str | Path = DEFAULT_RAW_PARQUET,
    dataset_name: str = DEFAULT_HF_DATASET_NAME,
    force_download: bool = False,
    min_code_chars: int = 20,
    max_code_chars: int = 30000,
) -> tuple[pd.DataFrame, DatasetLoadReport]:
    """Load `AggressiveBag/VKR_Dataset` from local cache or Hugging Face Hub."""
    raw_path = Path(local_raw_parquet)
    if raw_path.exists() and not force_download:
        df = pd.read_parquet(raw_path)
        source_label = f"{dataset_name} (local raw cache)"
    else:
        from datasets import load_dataset

        ds = load_dataset(dataset_name, split="train")
        df = ds.to_pandas()
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(raw_path, index=False)
        source_label = f"{dataset_name} (Hugging Face Hub)"

    return validate_and_clean_dataframe(
        df,
        source_name=source_label,
        min_code_chars=min_code_chars,
        max_code_chars=max_code_chars,
    )


def save_processed_dataset(
    df: pd.DataFrame,
    report: DatasetLoadReport,
    output_parquet: str | Path = DEFAULT_PROCESSED_PARQUET,
    summary_json: str | Path = DEFAULT_DATASET_SUMMARY_JSON,
) -> tuple[Path, Path]:
    """Save cleaned processed dataset parquet and JSON audit summary."""
    out_p = Path(output_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_p, index=False)

    sum_p = Path(summary_json)
    sum_p.parent.mkdir(parents=True, exist_ok=True)
    sum_p.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return out_p, sum_p
