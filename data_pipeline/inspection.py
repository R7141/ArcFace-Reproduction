"""Manifest inspection helpers (stage 3.1 review follow-up).

These functions back ``scripts/inspect_casia_manifest.py`` and are importable so
they can be unit-tested without spawning a subprocess.
"""

from __future__ import annotations

import random
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch

from .manifest import (
    ManifestError,
    Record,
    load_class_to_idx,
    read_manifest,
    safe_join,
    validate_manifest,
)
from .preprocessing import preprocess_image

__all__ = [
    "SampleCheck",
    "InspectionReport",
    "sample_records",
    "summarize_records",
    "check_sample_images",
    "inspect_manifest",
    "format_sample_range",
    "format_sample_summary",
    "format_failures",
]

EXPECTED_SHAPE = (3, 112, 112)
RANGE_TOLERANCE = 1e-5


@dataclass(frozen=True)
class SampleCheck:
    failures: tuple[tuple[str, str], ...]
    checked: int
    min_value: float | None
    max_value: float | None


@dataclass(frozen=True)
class InspectionReport:
    summary: dict
    sample: tuple[Record, ...]
    check: SampleCheck


def sample_records(
    records: Sequence[Record], limit: int, seed: int = 42
) -> tuple[Record, ...]:
    """Deterministically sample ``limit`` records (sorted for stable output)."""
    if limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")
    if limit == 0 or not records:
        return ()
    rng = random.Random(seed)
    picked = rng.sample(list(records), min(limit, len(records)))
    return tuple(sorted(picked, key=lambda record: record.relative_path))


def summarize_records(records: Sequence[Record]) -> dict:
    """Counts and per-class statistics; the median uses ``statistics.median``."""
    if not records:
        raise ManifestError("cannot summarise an empty manifest")
    counts = Counter(record.identity for record in records)
    sizes = sorted(counts.values())
    return {
        "records": len(records),
        "classes": len(counts),
        "per_class": {
            "min": min(sizes),
            "median": statistics.median(sizes),
            "max": max(sizes),
        },
    }


def check_sample_images(
    root: str | Path, records: Sequence[Record]
) -> SampleCheck:
    """Load sampled images and verify the frozen preprocessing contract."""
    failures: list[tuple[str, str]] = []
    min_value: float | None = None
    max_value: float | None = None

    for record in records:
        try:
            tensor = preprocess_image(safe_join(root, record.relative_path))
        except Exception as exc:  # noqa: BLE001 -报告需要具体路径
            failures.append(
                (record.relative_path, f"{type(exc).__name__}: {exc}")
            )
            continue

        problems: list[str] = []
        if tuple(tensor.shape) != EXPECTED_SHAPE:
            problems.append(f"shape {tuple(tensor.shape)} != {EXPECTED_SHAPE}")
        if tensor.dtype != torch.float32:
            problems.append(f"dtype {tensor.dtype} != torch.float32")
        if not torch.isfinite(tensor).all():
            problems.append("contains NaN/Inf")
        if tensor.numel():
            low = tensor.min().item()
            high = tensor.max().item()
            min_value = low if min_value is None else min(min_value, low)
            max_value = high if max_value is None else max(max_value, high)
            if low < -1.0 - RANGE_TOLERANCE or high > 1.0 + RANGE_TOLERANCE:
                problems.append(f"range [{low:.4f}, {high:.4f}] outside [-1, 1]")
        if problems:
            failures.append((record.relative_path, "; ".join(problems)))

    return SampleCheck(
        failures=tuple(failures),
        checked=len(records),
        min_value=min_value,
        max_value=max_value,
    )


def inspect_manifest(
    root: str | Path,
    manifest: str | Path,
    *,
    class_to_idx_path: str | Path | None = None,
    check_files: bool = True,
    limit: int = 5,
    seed: int = 42,
) -> InspectionReport:
    """Validate a manifest and check a deterministic sample of images."""
    mapping = (
        load_class_to_idx(class_to_idx_path) if class_to_idx_path is not None else None
    )
    validate_manifest(manifest, root, mapping, check_files=check_files)
    records = read_manifest(manifest)
    sample = sample_records(records, limit, seed)
    return InspectionReport(
        summary=summarize_records(records),
        sample=sample,
        check=check_sample_images(root, sample),
    )


def format_sample_range(check: SampleCheck) -> str:
    """Format the value range, tolerating the all-failed case (no values).

    When every sampled image fails to load, ``min_value``/``max_value`` are
    ``None``. Returning ``N/A`` here keeps the caller from formatting ``None``
    with ``:.4f`` (which raises ``TypeError``) and ensures the failure list is
    still printed afterwards.
    """
    if check.min_value is None or check.max_value is None:
        return "N/A (no sampled image could be loaded)"
    return f"[{check.min_value:.4f}, {check.max_value:.4f}]"


def format_sample_summary(check: SampleCheck) -> str:
    """One-line summary: ``ok/total ok, value range ...``."""
    if check.checked == 0:
        return "no images sampled"
    ok_count = check.checked - len(check.failures)
    return f"{ok_count}/{check.checked} ok, value range {format_sample_range(check)}"


def format_failures(check: SampleCheck) -> tuple[str, ...]:
    """``path: error`` lines for every failed sample (empty tuple if none)."""
    return tuple(
        f"{relative_path}: {error}" for relative_path, error in check.failures
    )
