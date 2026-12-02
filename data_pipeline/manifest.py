"""Manifest building / validation for CASIA-WebFace (stage 3.1).

The manifest is a CSV with exactly three columns::

    path,identity,label

``path`` is **relative to the dataset root** and always uses ``/`` separators,
so manifests are portable across machines. ``label`` is the integer from
``class_to_idx.json``.

Auditing rules:
* corrupt image files are **excluded** from the manifest and counted in
  ``corrupt_files.csv`` / ``inventory.json`` (never silently ignored);
* non-image files are counted as ``ignored_files``;
* identities are sorted by Unicode code point, so labels are reproducible.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable, Sequence

from PIL import Image

__all__ = [
    "IMAGE_SUFFIXES",
    "MANIFEST_COLUMNS",
    "Record",
    "ScannedImage",
    "ScanResult",
    "BuildResult",
    "DataPipelineError",
    "DatasetScanError",
    "ManifestError",
    "scan_dataset",
    "build_class_to_idx",
    "write_class_to_idx",
    "load_class_to_idx",
    "write_manifest",
    "read_manifest",
    "validate_manifest",
    "split_by_image",
    "build_manifest",
    "file_sha256",
]

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
MANIFEST_COLUMNS = ("path", "identity", "label")


class DataPipelineError(Exception):
    """Base error for the data pipeline."""


class DatasetScanError(DataPipelineError):
    """The raw dataset directory is missing / empty / malformed."""


class ManifestError(DataPipelineError):
    """A manifest or class mapping is invalid."""


@dataclass(frozen=True)
class Record:
    relative_path: str
    identity: str
    label: int


@dataclass(frozen=True)
class ScannedImage:
    relative_path: str
    identity: str


@dataclass(frozen=True)
class ScanResult:
    images: tuple[ScannedImage, ...]
    corrupt: tuple[tuple[str, str], ...]  # (relative path, error message)
    ignored_files: int


@dataclass(frozen=True)
class BuildResult:
    class_to_idx_path: Path
    train_manifest_path: Path
    val_manifest_path: Path | None
    corrupt_path: Path | None
    inventory_path: Path
    stats: dict


# ---------------------------------------------------------------------------
# scanning
# ---------------------------------------------------------------------------
def _relative_posix(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def scan_dataset(root: str | Path) -> ScanResult:
    """Walk ``root/<identity>/<image>`` and return valid images + audits.

    Corrupt files are verified with PIL and excluded; they are returned in
    ``ScanResult.corrupt`` so the caller can write an auditable list.
    """
    root = Path(root)
    if not root.is_dir():
        raise DatasetScanError(f"dataset root does not exist or is not a directory: {root}")

    images: list[ScannedImage] = []
    corrupt: list[tuple[str, str]] = []
    ignored = 0

    identity_dirs = sorted(
        (p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")),
        key=lambda p: p.name,
    )
    if not identity_dirs:
        raise DatasetScanError(
            f"no identity sub-directories found under {root}; "
            "expected <root>/<identity>/<image>"
        )

    for identity_dir in identity_dirs:
        identity = identity_dir.name
        for file in sorted(identity_dir.iterdir(), key=lambda p: p.name):
            if not file.is_file() or file.name.startswith("."):
                continue
            if file.suffix.lower() not in IMAGE_SUFFIXES:
                ignored += 1
                continue
            try:
                with Image.open(file) as image:
                    image.verify()
            except Exception as exc:  # noqa: BLE001 -审计需要记录所有解码错误
                corrupt.append(
                    (_relative_posix(file, root), f"{type(exc).__name__}: {exc}")
                )
                continue
            images.append(ScannedImage(_relative_posix(file, root), identity))

    return ScanResult(tuple(images), tuple(corrupt), ignored)


# ---------------------------------------------------------------------------
# class mapping
# ---------------------------------------------------------------------------
def build_class_to_idx(identities: Iterable[str]) -> dict[str, int]:
    """Map sorted unique identities to contiguous labels starting at 0."""
    unique = sorted(set(identities))
    if not unique:
        raise DatasetScanError("cannot build class_to_idx: no identities")
    return {identity: index for index, identity in enumerate(unique)}


def _check_mapping(mapping: dict[str, int], source: str) -> None:
    if not isinstance(mapping, dict) or not mapping:
        raise ManifestError(f"{source}: class mapping must be a non-empty dict")
    values = list(mapping.values())
    if any(not isinstance(value, int) or isinstance(value, bool) for value in values):
        raise ManifestError(f"{source}: class labels must be integers")
    if sorted(values) != list(range(len(values))):
        raise ManifestError(
            f"{source}: labels must be contiguous 0..{len(values) - 1}, got {sorted(values)[:10]}"
        )
    if any(value < 0 for value in values):
        raise ManifestError(f"{source}: labels must be non-negative")


def write_class_to_idx(path: str | Path, mapping: dict[str, int]) -> None:
    _check_mapping(mapping, str(path))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(mapping, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def load_class_to_idx(path: str | Path) -> dict[str, int]:
    path = Path(path)
    if not path.is_file():
        raise ManifestError(f"class mapping not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            mapping = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{path}: invalid JSON ({exc})") from exc
    _check_mapping(mapping, str(path))
    return mapping


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# manifest I/O
# ---------------------------------------------------------------------------
def _validate_relative_path(value: str, source: str) -> None:
    if not value:
        raise ManifestError(f"{source}: empty 'path' value")
    pure = PurePosixPath(value)
    if pure.is_absolute() or Path(value).is_absolute():
        raise ManifestError(f"{source}: absolute path is not allowed: {value!r}")
    if ".." in pure.parts:
        raise ManifestError(f"{source}: parent traversal is not allowed: {value!r}")


def write_manifest(path: str | Path, records: Sequence[Record]) -> None:
    if not records:
        raise ManifestError(f"{path}: refusing to write an empty manifest")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: (r.label, r.relative_path))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(MANIFEST_COLUMNS)
        for record in ordered:
            _validate_relative_path(record.relative_path, str(path))
            writer.writerow([record.relative_path, record.identity, record.label])


def read_manifest(path: str | Path) -> list[Record]:
    path = Path(path)
    if not path.is_file():
        raise ManifestError(f"manifest not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(MANIFEST_COLUMNS):
            raise ManifestError(
                f"{path}: expected header {list(MANIFEST_COLUMNS)}, "
                f"got {reader.fieldnames}"
            )
        records: list[Record] = []
        seen: set[str] = set()
        for line_number, row in enumerate(reader, start=2):
            relative_path = (row.get("path") or "").strip()
            identity = (row.get("identity") or "").strip()
            raw_label = (row.get("label") or "").strip()
            _validate_relative_path(relative_path, f"{path}:{line_number}")
            if not identity:
                raise ManifestError(f"{path}:{line_number}: empty 'identity'")
            try:
                label = int(raw_label)
            except ValueError as exc:
                raise ManifestError(
                    f"{path}:{line_number}: label must be an integer, got {raw_label!r}"
                ) from exc
            if relative_path in seen:
                raise ManifestError(
                    f"{path}:{line_number}: duplicate path {relative_path!r}"
                )
            seen.add(relative_path)
            records.append(Record(relative_path, identity, label))

    if not records:
        raise ManifestError(f"{path}: manifest has no data rows")
    return records


def validate_manifest(
    manifest_path: str | Path,
    root: str | Path,
    class_to_idx: dict[str, int] | None = None,
    *,
    check_files: bool = True,
) -> int:
    """Validate a manifest against the dataset root (and optional mapping).

    Returns the number of records. Raises ``ManifestError`` on the first
    problem, with the offending path/line in the message.
    """
    manifest_path = Path(manifest_path)
    root = Path(root)
    if not root.is_dir():
        raise ManifestError(f"dataset root not found: {root}")

    records = read_manifest(manifest_path)
    missing: list[str] = []
    for record in records:
        if class_to_idx is not None:
            expected = class_to_idx.get(record.identity)
            if expected is None:
                raise ManifestError(
                    f"{manifest_path}: identity {record.identity!r} missing from class_to_idx"
                )
            if expected != record.label:
                raise ManifestError(
                    f"{manifest_path}: {record.relative_path!r} has label "
                    f"{record.label}, expected {expected} for {record.identity!r}"
                )
        if check_files:
            full_path = root / record.relative_path
            if not full_path.is_file():
                missing.append(record.relative_path)

    if missing:
        preview = ", ".join(missing[:5])
        raise ManifestError(
            f"{manifest_path}: {len(missing)} referenced file(s) missing under {root}: {preview}"
        )
    return len(records)


# ---------------------------------------------------------------------------
# split
# ---------------------------------------------------------------------------
def split_by_image(
    records: Sequence[Record], val_ratio: float, seed: int = 42
) -> tuple[list[Record], list[Record]]:
    """Split images *within* each identity, keeping >=1 training image.

    The validation split is for monitoring only: identities appear in both
    sides, so it must not be reported as open-set performance. LFW (stage 3.4)
    remains the verification protocol.
    """
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}")
    if val_ratio == 0.0:
        return sorted(records, key=lambda r: r.relative_path), []

    by_identity: dict[str, list[Record]] = {}
    for record in records:
        by_identity.setdefault(record.identity, []).append(record)

    rng = random.Random(seed)
    train: list[Record] = []
    val: list[Record] = []
    for identity in sorted(by_identity):
        items = sorted(by_identity[identity], key=lambda r: r.relative_path)
        rng.shuffle(items)
        if len(items) < 2:
            train.extend(items)
            continue
        n_val = max(1, round(len(items) * val_ratio))
        n_val = min(n_val, len(items) - 1)
        val.extend(items[:n_val])
        train.extend(items[n_val:])

    return (
        sorted(train, key=lambda r: r.relative_path),
        sorted(val, key=lambda r: r.relative_path),
    )


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------
def build_manifest(
    root: str | Path,
    out_dir: str | Path,
    *,
    val_image_ratio: float = 0.0,
    seed: int = 42,
) -> BuildResult:
    """Scan ``root`` and write mapping, manifests, audits and inventory."""
    root = Path(root)
    out_dir = Path(out_dir)
    scan = scan_dataset(root)
    if not scan.images:
        raise DatasetScanError(
            f"no decodable images under {root}; "
            f"{len(scan.corrupt)} corrupt file(s) found"
        )

    mapping = build_class_to_idx(image.identity for image in scan.images)
    records = [
        Record(image.relative_path, image.identity, mapping[image.identity])
        for image in scan.images
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    class_to_idx_path = out_dir / "class_to_idx.json"
    write_class_to_idx(class_to_idx_path, mapping)

    train, val = split_by_image(records, val_image_ratio, seed)
    train_manifest_path = out_dir / "casia_train.csv"
    write_manifest(train_manifest_path, train)

    val_manifest_path: Path | None = None
    if val:
        val_manifest_path = out_dir / "casia_val.csv"
        write_manifest(val_manifest_path, val)

    corrupt_path: Path | None = None
    if scan.corrupt:
        corrupt_path = out_dir / "corrupt_files.csv"
        with corrupt_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(("path", "error"))
            for relative_path, error in scan.corrupt:
                writer.writerow((relative_path, error))

    counts = Counter(record.identity for record in records)
    sizes = sorted(counts.values())
    stats = {
        "root": str(root),
        "identities": len(mapping),
        "images": len(records),
        "train_images": len(train),
        "val_images": len(val),
        "corrupt_images": len(scan.corrupt),
        "ignored_files": scan.ignored_files,
        "per_class": {
            "min": min(sizes),
            "median": statistics.median(sizes),
            "max": max(sizes),
            "mean": round(sum(sizes) / len(sizes), 2),
        },
        "split": {
            "strategy": "per-identity image split (monitoring only)",
            "val_image_ratio": val_image_ratio,
            "seed": seed,
        },
        "class_to_idx_sha256": file_sha256(class_to_idx_path),
    }

    inventory_path = out_dir / "inventory.json"
    with inventory_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    return BuildResult(
        class_to_idx_path=class_to_idx_path,
        train_manifest_path=train_manifest_path,
        val_manifest_path=val_manifest_path,
        corrupt_path=corrupt_path,
        inventory_path=inventory_path,
        stats=stats,
    )
