"""Core analysis package for AI Code Attribution Agent."""

from analyzer.attribution_engine import (
    LABEL_AI,
    LABEL_HUMAN,
    LABEL_ML_AI,
    LABEL_ML_HUMAN,
    LABEL_UNCERTAIN,
    AttributionEngine,
    FileAttribution,
    ProjectAttribution,
)
from analyzer.code_parser import ParsedFile, parse_python_file, parse_python_source
from analyzer.dataset_loader import load_csv_dataset, load_vkr_dataset
from analyzer.feature_extractor import FileFeatures, extract_file_features
from analyzer.file_scanner import ScannedFile, ScanResult, scan_python_files
from analyzer.ml_model import MLAttributionModel, get_model_status, train_random_forest_model
from analyzer.report_generator import (
    build_project_report,
    generate_csv_report,
    generate_json_report,
    generate_text_report,
    save_report_bundle,
)

__all__ = [
    "AttributionEngine",
    "FileAttribution",
    "FileFeatures",
    "LABEL_AI",
    "LABEL_HUMAN",
    "LABEL_ML_AI",
    "LABEL_ML_HUMAN",
    "LABEL_UNCERTAIN",
    "MLAttributionModel",
    "ParsedFile",
    "ProjectAttribution",
    "ScanResult",
    "ScannedFile",
    "build_project_report",
    "extract_file_features",
    "generate_csv_report",
    "generate_json_report",
    "generate_text_report",
    "get_model_status",
    "load_csv_dataset",
    "load_vkr_dataset",
    "parse_python_file",
    "parse_python_source",
    "save_report_bundle",
    "scan_python_files",
    "train_random_forest_model",
]
