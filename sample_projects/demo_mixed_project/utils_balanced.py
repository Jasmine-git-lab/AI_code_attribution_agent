"""Small string and math helpers used across the demo project."""

import re


def slugify(text: str) -> str:
    """Convert text into a lowercase hyphenated slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s-]", "", text).strip().lower()
    return re.sub(r"[\s-]+", "-", cleaned)


def chunk_list(items, size):
    if size <= 0:
        raise ValueError("Chunk size must be positive")
    return [items[i : i + size] for i in range(0, len(items), size)]


def safe_mean(values):
    nums = [v for v in values if v is not None]
    return sum(nums) / len(nums) if nums else 0.0


def clamp_value(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def flatten_once(nested):
    result = []
    for group in nested:
        for item in group:
            result.append(item)
    return result
