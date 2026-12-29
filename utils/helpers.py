"""Shared helper functions for file handling, naming checks, and math."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

# Default directories excluded during recursive Python scanning.
DEFAULT_IGNORE_DIRS: frozenset[str] = frozenset(
    {
        ".venv",
        "venv",
        "env",
        ".env",
        "__pycache__",
        "site-packages",
        "dist-packages",
        "node_modules",
        "build",
        "dist",
        ".git",
        ".hg",
        ".svn",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".eggs",
        "eggs",
        ".idea",
        ".vscode",
        "htmlcov",
    }
)

# Common short variable names that are idiomatic in both human and AI code.
IDIOMATIC_SHORT_NAMES: frozenset[str] = frozenset(
    {
        "_",
        "i",
        "j",
        "k",
        "n",
        "m",
        "x",
        "y",
        "z",
        "e",
        "f",
        "v",
        "t",
        "p",
        "q",
        "r",
        "s",
        "df",
        "id",
        "fn",
        "cb",
        "ax",
        "fp",
        "fh",
        "db",
        "ts",
        "ui",
    }
)

SNAKE_CASE_RE = re.compile(r"^_*[a-z][a-z0-9_]*_*$")
PASCAL_CASE_RE = re.compile(r"^_*[A-Z][a-zA-Z0-9]*$")
CAMEL_CASE_RE = re.compile(r"^_*[a-z][a-zA-Z0-9]*[A-Z][a-zA-Z0-9]*$")
UPPER_CASE_RE = re.compile(r"^_*[A-Z][A-Z0-9_]*_*$")
TODO_FIXME_RE = re.compile(r"\b(TODO|FIXME|HACK|XXX|WIP|TEMP)\b", re.IGNORECASE)
STRUCTURED_DOC_RE = re.compile(
    r"(^\s*(Args|Arguments|Parameters|Params|Returns|Return|Raises|Yields|Attributes|Example|Examples)\s*:)"
    r"|(:(param|type|return|rtype|raises)\b)",
    re.MULTILINE | re.IGNORECASE,
)


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide safely, returning `default` when denominator is zero or falsy."""
    if not denominator:
        return default
    return numerator / denominator


def shannon_entropy(items: Iterable[str]) -> float:
    """Compute Shannon entropy (base 2) for a sequence of categorical tokens."""
    counts = Counter(items)
    total = sum(counts.values())
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy


def coefficient_of_variation(values: list[float]) -> float:
    """Compute population coefficient of variation (std / mean)."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    if mean == 0:
        return 0.0
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return math.sqrt(variance) / mean


def classify_identifier_style(name: str) -> str:
    """Classify a Python identifier into a naming convention category."""
    if not name or (name.startswith("__") and name.endswith("__")):
        return "dunder"
    stripped = name.strip("_")
    if not stripped:
        return "other"
    if UPPER_CASE_RE.match(name) and ("_" in stripped or len(stripped) > 1 and stripped.isupper()):
        return "UPPER_CASE"
    if SNAKE_CASE_RE.match(name):
        return "snake_case"
    if PASCAL_CASE_RE.match(name):
        return "PascalCase"
    if CAMEL_CASE_RE.match(name):
        return "camelCase"
    return "other"


def format_bytes(size_bytes: int) -> str:
    """Convert byte count into a human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def is_valid_directory(path_str: str) -> tuple[bool, str, Optional[Path]]:
    """Validate that a user-provided path string points to a readable directory."""
    if not path_str or not path_str.strip():
        return False, "Please enter a project directory path.", None
    cleaned = path_str.strip().strip('"').strip("'")
    try:
        path = Path(cleaned).expanduser().resolve()
    except (OSError, ValueError) as exc:
        return False, f"Invalid path syntax: {exc}", None
    if not path.exists():
        return False, f"Path does not exist: {path}", None
    if not path.is_dir():
        return False, f"Path is not a directory: {path}", None
    return True, "", path


def should_ignore_dir(dir_name: str, ignore_dirs: frozenset[str]) -> bool:
    """Return True if a directory name should be skipped during scanning."""
    lower = dir_name.lower()
    if lower in {d.lower() for d in ignore_dirs}:
        return True
    if lower.endswith(".egg-info") or lower.endswith(".dist-info"):
        return True
    return False


def pick_folder_dialog(initial_dir: Optional[str] = None) -> tuple[Optional[str], Optional[str]]:
    """Attempt to open a native OS folder selector dialog.

    Returns (selected_path, error_message). Falls back gracefully in headless
    or unsupported environments without crashing Streamlit.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.wm_attributes("-topmost", 1)
        except Exception:
            pass
        selected = filedialog.askdirectory(
            initialdir=initial_dir or str(Path.home()),
            title="Select Python Project Folder",
        )
        root.destroy()
        if selected:
            return str(Path(selected).resolve()), None
        return None, None
    except Exception as exc:
        return None, f"Native folder picker unavailable in this environment ({exc}). Please paste the path manually."


def clamp(value: float, low: float, high: float) -> float:
    """Clamp numeric value to [low, high]."""
    return max(low, min(high, value))


def truncate_text(text: str, max_chars: int = 120) -> str:
    """Truncate text cleanly for table/UI display."""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"
