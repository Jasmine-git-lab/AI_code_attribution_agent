"""Unit tests for the AI Code Attribution Agent core analyzer modules."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from analyzer.attribution_engine import (
    LABEL_AI,
    LABEL_HUMAN,
    LABEL_UNCERTAIN,
    AttributionEngine,
)
from analyzer.code_parser import parse_python_file
from analyzer.feature_extractor import extract_file_features
from analyzer.file_scanner import scan_python_files
from analyzer.report_generator import (
    build_project_report,
    generate_csv_report,
    generate_json_report,
    generate_text_report,
)


class TestFileScanner(unittest.TestCase):
    def test_scan_ignores_venv_and_pycache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")
            (root / "sub").mkdir()
            (root / "sub" / "mod.py").write_text("y = 2\n", encoding="utf-8")
            (root / ".venv").mkdir()
            (root / ".venv" / "lib.py").write_text("z = 3\n", encoding="utf-8")
            (root / "__pycache__").mkdir()
            (root / "__pycache__" / "cache.py").write_text("w = 4\n", encoding="utf-8")
            (root / "node_modules").mkdir()
            (root / "node_modules" / "ignored.py").write_text("k = 5\n", encoding="utf-8")
            (root / "notes.txt").write_text("not python\n", encoding="utf-8")

            result = scan_python_files(root)
            self.assertTrue(result.is_valid)
            rel_paths = [f.relative_path for f in result.files]
            self.assertEqual(rel_paths, ["app.py", "sub/mod.py"])
            self.assertIn(".venv", result.ignored_dirs_encountered)
            self.assertIn("__pycache__", result.ignored_dirs_encountered)
            self.assertIn("node_modules", result.ignored_dirs_encountered)

    def test_empty_project_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = scan_python_files(tmp)
            self.assertTrue(result.is_valid)
            self.assertTrue(result.is_empty)
            self.assertEqual(result.files, [])

    def test_invalid_folder_path(self) -> None:
        result = scan_python_files(r"C:\definitely\does\not\exist\xyz_12345")
        self.assertFalse(result.is_valid)
        self.assertTrue(len(result.errors) >= 1)


class TestCodeParser(unittest.TestCase):
    def test_ast_parsing_extracts_entities_and_counts(self) -> None:
        sample = '''"""Module doc."""

import os
from math import sqrt

# Top-level comment
class Calculator:
    """Simple calculator class."""

    def add(self, a: int, b: int) -> int:
        """Add two numbers."""
        return a + b  # inline comment


def compute_mean(values):
    total = 0
    for v in values:
        if v is not None:
            total += v
    return total / len(values) if values else 0
'''
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "sample.py"
            fp.write_text(sample, encoding="utf-8")
            parsed = parse_python_file(fp)

            self.assertTrue(parsed.ast_parsed)
            self.assertIsNone(parsed.read_error)
            self.assertIsNone(parsed.syntax_error)
            self.assertEqual(len(parsed.classes), 1)
            self.assertEqual(parsed.classes[0].name, "Calculator")
            self.assertEqual(len(parsed.functions), 2)
            self.assertEqual(parsed.num_import_statements, 2)
            self.assertEqual(parsed.num_loops, 1)
            self.assertGreaterEqual(parsed.num_conditionals, 2)
            self.assertEqual(parsed.comment_only_lines, 1)
            self.assertEqual(parsed.inline_comment_lines, 1)
            self.assertGreaterEqual(parsed.docstring_lines, 3)

    def test_invalid_python_syntax_handled_gracefully(self) -> None:
        broken = """# comment survives syntax error
def oops(a, b)
    return a + b
"""
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "broken.py"
            fp.write_text(broken, encoding="utf-8")
            parsed = parse_python_file(fp)

            self.assertFalse(parsed.ast_parsed)
            self.assertIsNotNone(parsed.syntax_error)
            self.assertEqual(parsed.syntax_error.lineno, 2)
            self.assertEqual(parsed.comment_only_lines, 1)
            self.assertEqual(parsed.total_lines, 3)


class TestFeatureExtractionAndAttribution(unittest.TestCase):
    def test_feature_extraction_populates_all_categories(self) -> None:
        sample = '''"""Sample module."""

def alpha(first_value: int, second_value: int) -> int:
    """Return combined total.

    Args:
        first_value: First integer input.
        second_value: Second integer input.

    Returns:
        Sum of inputs.
    """
    result = first_value + second_value
    return result

def beta(first_value: int, second_value: int) -> int:
    """Return product value.

    Args:
        first_value: First integer input.
        second_value: Second integer input.

    Returns:
        Product of inputs.
    """
    result = first_value * second_value
    return result
'''
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "mod.py"
            fp.write_text(sample, encoding="utf-8")
            parsed = parse_python_file(fp)
            feats = extract_file_features(parsed)

            self.assertEqual(feats.structural["num_functions"], 2)
            self.assertEqual(feats.documentation["docstring_frequency"], 1.0)
            self.assertEqual(feats.documentation["structured_docstring_ratio"], 1.0)
            self.assertGreater(feats.naming_formatting["avg_variable_name_length"], 0.0)
            self.assertIn(feats.complexity["complexity_source"], {"radon", "ast_mccabe"})
            self.assertGreater(feats.complexity["structural_similarity_max"], 0.5)
            self.assertGreater(feats.statistical["total_tokens"], 20)
            self.assertGreater(feats.statistical["token_entropy"], 0.0)

    def test_short_file_and_syntax_error_are_uncertain(self) -> None:
        engine = AttributionEngine(min_code_lines=15)
        with tempfile.TemporaryDirectory() as tmp:
            tiny = Path(tmp) / "__init__.py"
            tiny.write_text("VALUE = 1\n", encoding="utf-8")
            parsed_tiny = parse_python_file(tiny)
            attr_tiny = engine.evaluate_file(parsed_tiny, extract_file_features(parsed_tiny))
            self.assertEqual(attr_tiny.classification, LABEL_UNCERTAIN)
            self.assertEqual(attr_tiny.analysis_status, "too_small")

            broken = Path(tmp) / "broken.py"
            broken.write_text("def bad(\n    return 1\n", encoding="utf-8")
            parsed_broken = parse_python_file(broken)
            attr_broken = engine.evaluate_file(parsed_broken, extract_file_features(parsed_broken))
            self.assertEqual(attr_broken.classification, LABEL_UNCERTAIN)
            self.assertEqual(attr_broken.analysis_status, "syntax_error")

    def test_demo_project_end_to_end_and_exports(self) -> None:
        demo_dir = Path(__file__).resolve().parent.parent / "sample_projects" / "demo_mixed_project"
        self.assertTrue(demo_dir.exists(), "Demo project directory should exist")

        scan = scan_python_files(demo_dir)
        self.assertTrue(scan.is_valid)
        rel_paths = [f.relative_path for f in scan.files]
        self.assertNotIn(".venv/ignored_pkg.py", rel_paths)

        engine = AttributionEngine()
        parsed_list = []
        feat_list = []
        attr_list = []
        for sf in scan.files:
            p = parse_python_file(sf.path, relative_path=sf.relative_path)
            f = extract_file_features(p)
            a = engine.evaluate_file(p, f)
            parsed_list.append(p)
            feat_list.append(f)
            attr_list.append(a)

        by_name = {a.file_name: a for a in attr_list}
        self.assertEqual(by_name["broken_syntax.py"].classification, LABEL_UNCERTAIN)
        self.assertEqual(by_name["__init__.py"].classification, LABEL_UNCERTAIN)
        # Ensure heuristic mode never claims High confidence
        for attr in attr_list:
            self.assertNotEqual(attr.confidence_level, "High")

        proj = engine.summarize_project(parsed_list, attr_list)
        report = build_project_report(scan, parsed_list, feat_list, attr_list, proj)

        json_out = generate_json_report(report)
        loaded = json.loads(json_out)
        self.assertEqual(loaded["project_attribution"]["total_files"], len(scan.files))
        self.assertEqual(loaded["report_metadata"]["methodology_mode"], "heuristic_only")

        csv_out = generate_csv_report(report)
        self.assertIn("relative_path", csv_out)
        self.assertIn("service_uniform.py", csv_out)

        txt_out = generate_text_report(report)
        self.assertIn("IMPORTANT DISCLAIMER", txt_out)
        self.assertIn("HEURISTIC ESTIMATE ONLY", txt_out)

        # Verify direction sanity on carefully contrasted demo files
        self.assertEqual(by_name["service_uniform.py"].classification, LABEL_AI)
        self.assertEqual(by_name["script_organic.py"].classification, LABEL_HUMAN)


if __name__ == "__main__":
    unittest.main()
