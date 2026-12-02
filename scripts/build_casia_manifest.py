"""Build CASIA-WebFace manifests from a raw directory tree.

Usage::

    python scripts/build_casia_manifest.py \
        --raw data/raw/casia-webface \
        --out-dir data/manifests \
        --val-image-ratio 0.05

Outputs (inside ``--out-dir``):
* ``class_to_idx.json``  — sorted identity -> contiguous label
* ``casia_train.csv``    — path,identity,label
* ``casia_val.csv``      — only when ``--val-image-ratio > 0``
* ``corrupt_files.csv``  — only when corrupt images were found
* ``inventory.json``     — counts, distribution, mapping hash

The dataset itself is never modified or committed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline import DataPipelineError, build_manifest  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        required=True,
        help="dataset root laid out as <raw>/<identity>/<image>",
    )
    parser.add_argument(
        "--out-dir",
        default="data/manifests",
        help="directory for generated manifests (default: data/manifests)",
    )
    parser.add_argument(
        "--val-image-ratio",
        type=float,
        default=0.0,
        help="fraction of images per identity held out for monitoring (0 = no split)",
    )
    parser.add_argument("--seed", type=int, default=42, help="split seed")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = build_manifest(
            args.raw,
            args.out_dir,
            val_image_ratio=args.val_image_ratio,
            seed=args.seed,
        )
    except DataPipelineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result.stats, ensure_ascii=False, indent=2))
    print()
    print(f"class mapping : {result.class_to_idx_path}")
    print(f"train manifest: {result.train_manifest_path}")
    if result.val_manifest_path:
        print(f"val manifest  : {result.val_manifest_path}")
    if result.corrupt_path:
        print(f"corrupt list  : {result.corrupt_path}")
    print(f"inventory     : {result.inventory_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
