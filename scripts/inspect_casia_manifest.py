"""Inspect and validate a CASIA-WebFace manifest without training.

Usage::

    python scripts/inspect_casia_manifest.py \
        --root data/raw/casia-webface \
        --manifest data/manifests/casia_train.csv \
        --class-to-idx data/manifests/class_to_idx.json \
        --limit 5 --seed 42

Checks header, labels, file existence, then loads a deterministic random sample
and verifies RGB / 112x112 / float32 / range [-1,1]. Exits non-zero if any check
fails (validation or sampled image).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline import (  # noqa: E402
    ManifestError,
    format_failures,
    format_sample_summary,
    inspect_manifest,
)


def _non_negative_int(value: str) -> int:
    """argparse type: reject negative sampling sizes with a clear message."""
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError(
            "must be >= 0 (0 disables image sampling)"
        )
    return number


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
    parser.add_argument(
        "--limit",
        type=_non_negative_int,
        default=5,
        help="sample size (0 disables image sampling)",
    )
    parser.add_argument("--seed", type=int, default=42, help="sampling seed")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = inspect_manifest(
            args.root,
            args.manifest,
            class_to_idx_path=args.class_to_idx,
            check_files=not args.no_check_files,
            limit=args.limit,
            seed=args.seed,
        )
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary = report.summary
    print(f"manifest : {args.manifest}")
    print(f"root     : {args.root}")
    print(f"records  : {summary['records']}")
    print(f"classes  : {summary['classes']}")
    print(
        "per-class: min={min} median={median} max={max}".format(
            **summary["per_class"]
        )
    )
    print()

    for record in report.sample:
        print(f"  {record.label:>6d}  {record.identity:<24s} {record.relative_path}")

    check = report.check
    if check.checked:
        print()
        print(f"sample   : {format_sample_summary(check)}")
    if check.failures:
        print("failed images:", file=sys.stderr)
        for line in format_failures(check):
            print(f"  {line}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
