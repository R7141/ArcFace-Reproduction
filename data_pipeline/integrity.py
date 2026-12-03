"""Integrity inspection for the InsightFace ``faces_webface_112x112`` bundle.

The checkers here are deliberately free of any dataset download: they only read
what is already on disk and return an auditable report that both
``scripts/check_insightface_dataset.py`` and the test-suite consume.  Every
number is either measured directly or reported as ``None`` when it was not
checked - the report never guesses.

Two audits are available for the RecordIO bundle:

``scan="boundary"``
    Walk every record header until the first non-image record.  On the shipped
    bundle that stops after 490,623 image records, so it is a complete count.

``scan="sample"``
    Check a bounded number of records around a few anchors.  Used by the test
    suite where a 490k-header walk would be too slow.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Dict, List, Optional, Tuple, Union

from .manifest import DataPipelineError, file_sha256
from .recordio import RecordIOError, RecordIOReader
from .train_list import (
    LstError,
    annotated_entries,
    build_class_mapping,
    check_label_consistency,
    read_train_lst,
)
from .verification import SIX_BINS, VerificationError, VerificationSet, load_verification_set

__all__ = [
    "RecordBundleReport",
    "VerificationReport",
    "inspect_record_bundle",
    "inspect_verification_bins",
]

PathLike = Union[str, Path]


class IntegrityError(DataPipelineError):
    """The bundle failed a structural check that must not be ignored."""


@dataclass(frozen=True)
class RecordBundleReport:
    root: str
    rec_bytes: int
    idx_bytes: int
    lst_bytes: int
    index_entries: int
    lst_rows: int
    lst_annotated_rows: int
    identities: int
    labels_match_mapping: bool
    image_records: int
    placeholder_records: int
    alignment_ok: bool
    header_scan: str
    decode_sampled: int
    decode_ok: int
    decode_failed: int
    decode_rate: Optional[float]
    image_sizes: Dict[str, int] = field(default_factory=dict)
    expected_size: Tuple[int, int] = (112, 112)
    per_identity_min: Optional[int] = None
    per_identity_median: Optional[float] = None
    per_identity_max: Optional[int] = None
    class_to_idx_sha256: Optional[str] = None
    problems: Tuple[str, ...] = ()
    sequence_checked: int = 0
    sequence_mismatches: int = 0

    @property
    def decode_rate_pct(self) -> Optional[float]:
        return None if self.decode_rate is None else round(self.decode_rate * 100, 2)

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["expected_size"] = list(self.expected_size)
        return payload


@dataclass(frozen=True)
class VerificationReport:
    name: str
    path: str
    file_bytes: int
    images: int
    pairs: int
    expected_pairs: Optional[int]
    decode_sampled: int
    decode_ok: int
    decode_failed: int
    decode_rate: Optional[float]
    image_sizes: Dict[str, int] = field(default_factory=dict)
    problems: Tuple[str, ...] = ()

    @property
    def decode_rate_pct(self) -> Optional[float]:
        return None if self.decode_rate is None else round(self.decode_rate * 100, 2)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _size_key(image) -> str:  # type: ignore[no-untyped-def]
    return f"{image.width}x{image.height}"


def _listing_is_blank(path: Path) -> bool:
    """True when ``train.lst`` has no non-empty lines (only blank/whitespace)."""
    with path.open("r", encoding="utf-8", errors="strict") as handle:
        return all(not line.strip() for line in handle)


def _decode(jpeg: bytes) -> Tuple[bool, Optional[Tuple[int, int]]]:
    from io import BytesIO

    from PIL import Image

    if not jpeg.startswith(b"\xff\xd8"):
        return False, None
    try:
        with Image.open(BytesIO(jpeg)) as image:
            rgb = image.convert("RGB")
            rgb.load()
    except Exception:  # noqa: BLE001 - counted, not raised
        return False, None
    return True, (rgb.width, rgb.height)


def inspect_record_bundle(
    root: PathLike,
    *,
    sample: int = 512,
    scan: str = "boundary",
    seed: int = 42,
) -> RecordBundleReport:
    """Inspect ``train.rec`` / ``train.idx`` / ``train.lst`` under ``root``."""

    if scan not in ("boundary", "sample"):
        raise ValueError(f"scan must be 'boundary' or 'sample', got {scan!r}")

    root = Path(root)
    rec_path, idx_path, lst_path = (
        root / "train.rec",
        root / "train.idx",
        root / "train.lst",
    )
    problems: List[str] = []
    for path in (rec_path, idx_path, lst_path):
        if not path.is_file():
            raise FileNotFoundError(f"dataset file not found: {path}")

    try:
        entries = read_train_lst(lst_path)
    except LstError:
        if not _listing_is_blank(lst_path):
            raise
        entries = []
    image_rows = annotated_entries(entries)
    if entries:
        mapping = build_class_mapping(entries)
        mismatches = check_label_consistency(entries, mapping)
    else:
        mapping = {}
        mismatches = []
    if not entries:
        problems.append(
            f"{lst_path.name}: listing is empty; no training identities or rows"
        )
    elif not image_rows:
        problems.append(
            f"{lst_path.name}: no annotated image rows; "
            "an empty training listing is not a valid dataset"
        )
    if mismatches:
        problems.append(
            f"{len(mismatches)} listing row(s) disagree with the class mapping "
            f"(first at line {mismatches[0][0]})"
        )

    reader = RecordIOReader(rec_path, idx_path)
    image_rows_count = len(image_rows)
    sequence_checked = 0
    sequence_mismatches: List[Tuple[int, int, int]] = []

    if scan == "boundary":
        leading = reader.scan_leading_images()
        image_records = leading.count
        sequence_checked = leading.count
        sequence_mismatches = list(leading.sequence_mismatches)
        header_scan = "full boundary walk"
    else:
        ok = True
        total_records = len(reader)
        if image_rows_count == 0:
            # No annotated rows: there is no meaningful boundary to probe.
            # Record this explicitly instead of building record 0 / -1 probes.
            ok = False
            image_records = 0
        elif total_records < image_rows_count:
            # A short index makes the boundary probes below meaningless: the
            # last annotated rows simply have no record.  Never let skipped
            # out-of-range probes count as a successful alignment check.
            ok = False
            image_records = total_records
            problems.append(
                f"RecordIO index has {total_records} record(s) but "
                f"{lst_path.name} annotates {image_rows_count} image row(s): "
                "alignment cannot hold"
            )
        else:
            checks = [(0, True), (image_rows_count - 1, True)]
            if total_records > image_rows_count:
                checks.append((image_rows_count, False))
            for index, expected_image in checks:
                if not 0 <= index < total_records:
                    ok = False
                    problems.append(
                        f"boundary probe at record {index} is outside the index "
                        f"({total_records} record(s))"
                    )
                    continue
                if reader.is_image(index) != expected_image:
                    ok = False
                    problems.append(
                        f"record {index} is "
                        f"{'an image' if expected_image is False else 'not an image'}"
                    )
            image_records = image_rows_count if ok else -1
        header_scan = "sampled boundary probes"

    placeholder_records = max(len(reader) - max(image_records, 0), 0)
    alignment_ok = image_rows_count > 0 and image_records == image_rows_count
    if not alignment_ok:
        problems.append(
            f"{image_records} image record(s) vs {len(image_rows)} annotated "
            "listing rows"
        )

    # -- decode sampling ---------------------------------------------------
    rng = random.Random(seed)
    candidates = list(range(min(image_records, len(reader)))) if image_records > 0 else []
    picked = rng.sample(candidates, min(sample, len(candidates))) if candidates else []

    if scan == "sample":
        probe_indices = [0]
        if image_rows_count:
            probe_indices.append(image_rows_count - 1)
        for index in sorted(set(probe_indices) | set(picked)):
            if 0 <= index < len(reader) and reader.is_image(index):
                sequence_checked += 1
                header = reader.header(index)
                key = reader.key(index)
                if header.sequence != key:
                    sequence_mismatches.append((index, key, header.sequence))

    decode_ok = 0
    decode_failed = 0
    sizes: Counter[str] = Counter()
    for index in picked:
        try:
            ok, size = _decode(reader.read_image(index))
        except RecordIOError:
            ok, size = False, None
        if ok and size is not None:
            decode_ok += 1
            sizes[f"{size[0]}x{size[1]}"] += 1
        else:
            decode_failed += 1
    decode_rate = None if not picked else decode_ok / len(picked)

    unexpected_sizes = {k: v for k, v in sizes.items() if k != "112x112"}
    if unexpected_sizes:
        problems.append(
            "unexpected decoded sizes: "
            + ", ".join(f"{k} ({v})" for k, v in sorted(unexpected_sizes.items()))
        )

    if sequence_mismatches:
        first_index, first_key, first_sequence = sequence_mismatches[0]
        problems.append(
            f"{len(sequence_mismatches)} image record(s) have a header sequence "
            f"that differs from the idx key (first: record {first_index}, "
            f"key {first_key}, sequence {first_sequence})"
        )

    counts = Counter(entry.identity for entry in image_rows)
    values = sorted(counts.values())

    mapping_path = root / "class_to_idx.json"
    mapping_sha = file_sha256(mapping_path) if mapping_path.is_file() else None

    return RecordBundleReport(
        root=str(root),
        rec_bytes=rec_path.stat().st_size,
        idx_bytes=idx_path.stat().st_size,
        lst_bytes=lst_path.stat().st_size,
        index_entries=len(reader),
        lst_rows=len(entries),
        lst_annotated_rows=len(image_rows),
        identities=len(mapping),
        labels_match_mapping=not mismatches,
        image_records=image_records,
        placeholder_records=placeholder_records,
        alignment_ok=alignment_ok,
        header_scan=header_scan,
        decode_sampled=len(picked),
        decode_ok=decode_ok,
        decode_failed=decode_failed,
        decode_rate=decode_rate,
        image_sizes=dict(sorted(sizes.items())),
        per_identity_min=min(values) if values else None,
        per_identity_median=median(values) if values else None,
        per_identity_max=max(values) if values else None,
        class_to_idx_sha256=mapping_sha,
        problems=tuple(problems),
        sequence_checked=sequence_checked,
        sequence_mismatches=len(sequence_mismatches),
    )


def inspect_verification_bins(
    root: PathLike,
    *,
    sample: int = 64,
    seed: int = 42,
    names: Tuple[str, ...] = SIX_BINS,
) -> List[VerificationReport]:
    """Inspect the ``.bin`` verification sets found under ``root``."""

    root = Path(root)
    rng = random.Random(seed)
    reports: List[VerificationReport] = []

    for name in names:
        path = root / name
        if not path.is_file():
            reports.append(
                VerificationReport(
                    name=name,
                    path=str(path),
                    file_bytes=0,
                    images=0,
                    pairs=0,
                    expected_pairs=None,
                    decode_sampled=0,
                    decode_ok=0,
                    decode_failed=0,
                    decode_rate=None,
                    problems=(f"file not found: {path}",),
                )
            )
            continue

        try:
            loaded: VerificationSet = load_verification_set(path)
        except VerificationError as exc:
            reports.append(
                VerificationReport(
                    name=name,
                    path=str(path),
                    file_bytes=path.stat().st_size,
                    images=0,
                    pairs=0,
                    expected_pairs=None,
                    decode_sampled=0,
                    decode_ok=0,
                    decode_failed=0,
                    decode_rate=None,
                    problems=(str(exc),),
                )
            )
            continue

        problems: List[str] = []
        if loaded.num_images != loaded.num_pairs * 2:
            problems.append(
                f"{loaded.num_images} images for {loaded.num_pairs} pairs"
            )

        picked = rng.sample(
            range(loaded.num_images), min(sample, loaded.num_images)
        )
        decode_ok = 0
        decode_failed = 0
        sizes: Counter[str] = Counter()
        for index in picked:
            try:
                image = loaded.face(index)
                image.load()
            except Exception:  # noqa: BLE001 - counted, not raised
                decode_failed += 1
                continue
            decode_ok += 1
            sizes[_size_key(image)] += 1

        unexpected = {k: v for k, v in sizes.items() if k != "112x112"}
        if unexpected:
            problems.append(
                "unexpected decoded sizes: "
                + ", ".join(f"{k} ({v})" for k, v in sorted(unexpected.items()))
            )

        reports.append(
            VerificationReport(
                name=name,
                path=str(path),
                file_bytes=path.stat().st_size,
                images=loaded.num_images,
                pairs=loaded.num_pairs,
                expected_pairs=None,
                decode_sampled=len(picked),
                decode_ok=decode_ok,
                decode_failed=decode_failed,
                decode_rate=None if not picked else decode_ok / len(picked),
                image_sizes=dict(sorted(sizes.items())),
                problems=tuple(problems),
            )
        )

    return reports
