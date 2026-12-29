"""Recursive Python project file scanner.

Scans a local directory for `.py` files without modifying any files and
skips virtual environments, caches, build artifacts, and dependency folders.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from utils.helpers import DEFAULT_IGNORE_DIRS, is_valid_directory, should_ignore_dir


@dataclass
class ScannedFile:
    """Metadata for a discovered Python source file."""

    path: Path
    relative_path: str
    size_bytes: int


@dataclass
class ScanResult:
    """Result of recursively scanning a project directory."""

    root_path: Optional[Path]
    files: list[ScannedFile] = field(default_factory=list)
    skipped_files: list[dict[str, str]] = field(default_factory=list)
    ignored_dirs_encountered: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    truncated: bool = False

    @property
    def is_valid(self) -> bool:
        return self.root_path is not None and not self.errors

    @property
    def is_empty(self) -> bool:
        return len(self.files) == 0


def scan_python_files(
    root_dir: str | Path,
    extra_ignore_dirs: Optional[Iterable[str]] = None,
    max_files: int = 2000,
    max_file_size_bytes: int = 5 * 1024 * 1024,
) -> ScanResult:
    """Recursively discover `.py` files in `root_dir`.

    Never follows directory symlinks to avoid infinite loops and never modifies
    any file in the scanned project.
    """
    valid, error_msg, resolved_root = is_valid_directory(str(root_dir))
    if not valid or resolved_root is None:
        return ScanResult(root_path=None, errors=[error_msg])

    ignore_dirs = set(DEFAULT_IGNORE_DIRS)
    if extra_ignore_dirs:
        for item in extra_ignore_dirs:
            cleaned = item.strip()
            if cleaned:
                ignore_dirs.add(cleaned)
    ignore_frozen = frozenset(ignore_dirs)

    discovered: list[ScannedFile] = []
    skipped: list[dict[str, str]] = []
    ignored_seen: set[str] = set()
    errors: list[str] = []
    truncated = False

    def _on_walk_error(os_err: OSError) -> None:
        errors.append(f"Directory access warning: {os_err}")

    try:
        for current_root, dirnames, filenames in os.walk(
            resolved_root,
            topdown=True,
            followlinks=False,
            onerror=_on_walk_error,
        ):
            # Filter out ignored directories in-place so os.walk does not descend.
            kept_dirs: list[str] = []
            for d in sorted(dirnames):
                if should_ignore_dir(d, ignore_frozen):
                    ignored_seen.add(d)
                else:
                    kept_dirs.append(d)
            dirnames[:] = kept_dirs

            current_path = Path(current_root)
            for fname in sorted(filenames):
                if not fname.lower().endswith(".py"):
                    continue

                full_path = current_path / fname
                try:
                    rel_path = str(full_path.relative_to(resolved_root)).replace("\\", "/")
                except ValueError:
                    rel_path = str(full_path).replace("\\", "/")

                if len(discovered) >= max_files:
                    truncated = True
                    skipped.append(
                        {
                            "relative_path": rel_path,
                            "reason": f"Exceeded max_files limit ({max_files})",
                        }
                    )
                    continue

                try:
                    stat_info = full_path.stat()
                except OSError as exc:
                    skipped.append(
                        {
                            "relative_path": rel_path,
                            "reason": f"Unreadable file metadata: {exc}",
                        }
                    )
                    continue

                if stat_info.st_size > max_file_size_bytes:
                    skipped.append(
                        {
                            "relative_path": rel_path,
                            "reason": f"File too large ({stat_info.st_size} bytes > {max_file_size_bytes} bytes)",
                        }
                    )
                    continue

                discovered.append(
                    ScannedFile(
                        path=full_path,
                        relative_path=rel_path,
                        size_bytes=stat_info.st_size,
                    )
                )
    except OSError as exc:
        errors.append(f"Failed to scan project directory: {exc}")

    return ScanResult(
        root_path=resolved_root,
        files=discovered,
        skipped_files=skipped,
        ignored_dirs_encountered=sorted(ignored_seen),
        errors=errors,
        truncated=truncated,
    )
