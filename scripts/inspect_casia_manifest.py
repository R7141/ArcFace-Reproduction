"""Inspect and validate a CASIA-WebFace manifest without training.

Usage::

    python scripts/inspect_casia_manifest.py \
        --root data/raw/casia-webface \
        --manifest data/manifests/casia_train.csv \
        --class-to-idx data/manifests/class_to_idx.json \
        --limit 5

Checks header, labels, file existence and prints a small sample plus per-class
statistics. Exits non-zero on the first validation error.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline import (  # noqa: E402
    ManifestError,
    load_class_to_idx,
    read_manifest,
    validate_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="dataset root")
    parser.add_argument("--manifest", required=True, help="manifest CSV")
    parser.add_argument(
        "--class-to-idx",
        default=None,
        help="optional class_to_idx.json to cross-check labels",
    )
    parser.add_argument(
        "--no-check-files",
        action="store_true",
        help="skip checking that every referenced image exists",
    )
    parser.add_argument("--limit", type=int, default=5, help="sample rows to print")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        mapping = (
            load_class_to_idx(args.class_to_idx) if args.class_to_idx else None
        )
        count = validate_manifest(
            args.manifest,
            args.root,
            mapping,
            check_files=not args.no_check_files,
        )
        records = read_manifest(args.manifest)
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    counts = Counter(record.identity for record in records)
    sizes = sorted(counts.values())
    print(f"manifest : {args.manifest}")
    print(f"root     : {args.root}")
    print(f"records  : {count}")
    print(f"classes  : {len(counts)}")
    print(f"per-class: min={sizes[0]} median={sizes[len(sizes) // 2]} max={sizes[-1]}")
    if mapping is not None:
        print(f"mapping  : {len(mapping)} identities")
    print()
    for record in records[: max(0, args.limit)]:
        print(f"  {record.label:>6d}  {record.identity:<24s} {record.relative_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
