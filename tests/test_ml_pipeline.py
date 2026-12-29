"""Unit tests for the ML dataset loader, RandomForest pipeline, and engine integration."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from analyzer.attribution_engine import (
    LABEL_HUMAN,
    LABEL_ML_AI,
    LABEL_ML_HUMAN,
    LABEL_UNCERTAIN,
    AttributionEngine,
)
from analyzer.code_parser import parse_python_file, parse_python_source
from analyzer.dataset_loader import load_csv_dataset, validate_and_clean_dataframe
from analyzer.feature_extractor import extract_file_features
from analyzer.file_scanner import scan_python_files
from analyzer.ml_model import (
    ML_FEATURE_COLUMNS,
    MLAttributionModel,
    extract_features_from_dataframe,
    features_to_vector_dict,
    get_model_status,
    train_random_forest_model,
)
from analyzer.report_generator import (
    build_project_report,
    generate_csv_report,
    generate_json_report,
    generate_text_report,
)


def _make_synthetic_test_dataframe() -> pd.DataFrame:
    """Create a tiny in-memory fixture strictly for unit testing ML code paths.

    NOTE: This is ONLY a software unit-test fixture verifying pipeline plumbing,
    splitting, saving/loading, and fallback logic — NEVER used to train the
    shipped production model (which uses real AggressiveBag/VKR_Dataset rows).
    """
    rows = []
    for qid in range(10):
        human_code = (
            f"def calc_{qid}(x, y):\n"
            f"    # quick helper\n"
            f"    res = x + y + {qid}\n"
            f"    if res > 10:\n"
            f"        return res * 2\n"
            f"    return res\n"
        )
        ai_code = (
            f'"""Module doc for task {qid}."""\n\n'
            f"def compute_result_{qid}(first_value: int, second_value: int) -> int:\n"
            f'    """Compute validated result.\n\n'
            f"    Args:\n"
            f"        first_value: First integer input.\n"
            f"        second_value: Second integer input.\n\n"
            f"    Returns:\n"
            f"        Computed integer outcome.\n"
            f'    """\n'
            f"    try:\n"
            f"        intermediate_value = first_value + second_value + {qid}\n"
            f"        return intermediate_value\n"
            f"    except Exception:\n"
            f"        return 0\n"
        )
        rows.append({"id": f"h_{qid}", "question_id": f"q{qid}", "code": human_code, "label": 0})
        rows.append({"id": f"a_{qid}", "question_id": f"q{qid}", "code": ai_code, "label": 1})
    return pd.DataFrame(rows)


class TestDatasetLoader(unittest.TestCase):
    def test_valid_csv_dedup_and_conflicting_label_removal(self) -> None:
        df = pd.DataFrame(
            [
                {"id": "1", "question_id": "q1", "code": "def foo(a, b):\n    return a + b\n", "label": 0},
                # Exact duplicate of row 1 -> should be deduplicated
                {"id": "2", "question_id": "q2", "code": "def foo(a, b):\n    return a + b\n", "label": 0},
                # Conflicting label duplicate -> BOTH copies dropped
                {"id": "3", "question_id": "q3", "code": "def clash(x):\n    return x * 2 + 1\n", "label": 0},
                {"id": "4", "question_id": "q3", "code": "def clash(x):\n    return x * 2 + 1\n", "label": 1},
                # Valid AI sample
                {"id": "5", "question_id": "q4", "code": "def bar(value: int) -> int:\n    return value + 10\n", "label": 1},
                # Invalid label -> dropped
                {"id": "6", "question_id": "q5", "code": "def bad(z):\n    return z\n", "label": 9},
                # Empty code -> dropped
                {"id": "7", "question_id": "q6", "code": "   ", "label": 0},
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "test_data.csv"
            df.to_csv(csv_path, index=False)
            clean_df, report = load_csv_dataset(csv_path)

            self.assertEqual(report.raw_rows, 7)
            self.assertEqual(report.dropped_exact_duplicates, 1)
            self.assertEqual(report.dropped_conflicting_duplicates, 2)
            self.assertEqual(report.dropped_invalid_labels, 1)
            self.assertEqual(report.dropped_missing_or_empty, 1)
            self.assertEqual(report.final_rows, 2)
            self.assertEqual(report.human_count, 1)
            self.assertEqual(report.ai_count, 1)
            self.assertTrue(report.has_question_id)

    def test_invalid_datasets_raise_clear_errors(self) -> None:
        with self.assertRaises(ValueError):
            validate_and_clean_dataframe(pd.DataFrame(), "empty")

        with self.assertRaises(ValueError):
            validate_and_clean_dataframe(pd.DataFrame([{"text": "x=1", "label": 0}]), "missing_code")

        with self.assertRaises(ValueError):
            validate_and_clean_dataframe(
                pd.DataFrame([{"code": "def only_human():\n    return 42\n", "label": 0}]),
                "single_class",
            )

        with self.assertRaises(FileNotFoundError):
            load_csv_dataset("C:/does/not/exist/fake_dataset.csv")


class TestMLPipelineParityAndIntegration(unittest.TestCase):
    def test_train_vs_file_feature_extraction_parity(self) -> None:
        code = (
            '"""Demo module."""\n\n'
            "def add_nums(first_num: int, second_num: int) -> int:\n"
            '    """Add two integers."""\n'
            "    total = first_num + second_num\n"
            "    return total\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "parity.py"
            fp.write_text(code, encoding="utf-8")

            f_mem = features_to_vector_dict(extract_file_features(parse_python_source(code, "parity.py")))
            f_file = features_to_vector_dict(extract_file_features(parse_python_file(fp)))

            for col in ML_FEATURE_COLUMNS:
                v1, v2 = f_mem[col], f_file[col]
                if pd.isna(v1) and pd.isna(v2):
                    continue
                self.assertEqual(v1, v2, f"Feature mismatch between memory and file parsing for '{col}'")

    def test_group_split_save_load_predict_and_engine_fallback(self) -> None:
        raw_df = _make_synthetic_test_dataframe()
        clean_df, audit = validate_and_clean_dataframe(raw_df, "unit_test_fixture")
        feat_df, skipped = extract_features_from_dataframe(clean_df, max_workers=1)
        self.assertEqual(skipped, 0)
        self.assertEqual(len(feat_df), 20)

        model = train_random_forest_model(
            feat_df,
            dataset_source="unit_test_fixture",
            dataset_audit=audit.to_dict(),
            test_size=0.3,
            n_estimators=40,
            cv_folds=3,
        )
        self.assertTrue(model.metadata["leakage_checks"]["question_id_disjoint"])
        self.assertTrue(model.metadata["leakage_checks"]["code_hash_disjoint"])
        self.assertTrue(model.metadata["cross_validation"]["performed"])

        with tempfile.TemporaryDirectory() as tmp:
            m_path = Path(tmp) / "rf.joblib"
            meta_path = Path(tmp) / "meta.json"
            model.save(m_path, meta_path)

            status = get_model_status(m_path, meta_path)
            self.assertTrue(status["is_trained"])

            reloaded = MLAttributionModel.load(m_path)
            self.assertIsNotNone(reloaded)

            # Missing model status
            missing_status = get_model_status(Path(tmp) / "missing.joblib", Path(tmp) / "missing.json")
            self.assertFalse(missing_status["is_trained"])
            self.assertEqual(missing_status["status_label"], "ML model not trained")

            # Predict with strict uncertainty threshold > 1.0 -> guarantees Uncertain branch
            sample_code = raw_df.iloc[1]["code"]
            parsed_s = parse_python_source(sample_code, "sample.py")
            feats_s = extract_file_features(parsed_s)
            pred_unc = reloaded.predict_file(feats_s, uncertainty_threshold=1.01)
            self.assertTrue(pred_unc.is_uncertain)
            self.assertEqual(pred_unc.predicted_class, "uncertain")
            self.assertTrue(len(pred_unc.top_contributing_features) > 0)

            # Engine mode="ml" with NO model -> never fabricates prediction
            eng_no_ml = AttributionEngine(ml_model=None, analysis_mode="ml")
            attr_unavail = eng_no_ml.evaluate_file(parsed_s, feats_s)
            self.assertEqual(attr_unavail.analysis_status, "ml_unavailable")
            self.assertEqual(attr_unavail.classification, LABEL_UNCERTAIN)
            self.assertIsNone(attr_unavail.ai_probability)

            # Engine mode="auto" with NO model -> falls back to heuristic cleanly
            eng_fallback = AttributionEngine(min_code_lines=5, ml_model=None, analysis_mode="auto")
            attr_fb = eng_fallback.evaluate_file(parsed_s, feats_s)
            self.assertEqual(attr_fb.methodology_mode, "heuristic_fallback")

            # Engine mode="auto" WITH model -> runs ML + code-line-weighted project summary + exports
            proj_dir = Path(tmp) / "proj"
            proj_dir.mkdir()
            (proj_dir / "mod_a.py").write_text(raw_df.iloc[0]["code"], encoding="utf-8")
            (proj_dir / "mod_b.py").write_text(raw_df.iloc[1]["code"], encoding="utf-8")
            scan = scan_python_files(proj_dir)

            eng_ml = AttributionEngine(min_code_lines=4, ml_model=reloaded, analysis_mode="auto", ml_uncertainty_threshold=0.55)
            ps = [parse_python_file(sf.path, sf.relative_path) for sf in scan.files]
            fs = [extract_file_features(p) for p in ps]
            ats = [eng_ml.evaluate_file(p, f) for p, f in zip(ps, fs)]
            proj = eng_ml.summarize_project(ps, ats)

            self.assertEqual(proj.methodology_mode, "ml_random_forest")
            self.assertIsNotNone(proj.weighted_ai_score)
            self.assertEqual(proj.analyzed_code_lines, sum(p.code_lines for p in ps))
            for a in ats:
                self.assertIn(a.classification, {LABEL_ML_HUMAN, LABEL_ML_AI, LABEL_UNCERTAIN})
                self.assertNotEqual(a.classification, LABEL_HUMAN)

            rep = build_project_report(scan, ps, fs, ats, proj)
            rep_json = json.loads(generate_json_report(rep))
            self.assertEqual(rep_json["report_metadata"]["methodology_mode"], "ml_random_forest")
            self.assertIn("ai_probability", generate_csv_report(rep))
            self.assertIn("ML ESTIMATE", generate_text_report(rep))


if __name__ == "__main__":
    unittest.main()
