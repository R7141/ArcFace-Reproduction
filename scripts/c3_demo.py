"""Minimal Stage C3 demo: image -> 512-D embedding -> SQLite -> read back.

Examples
--------
Synthetic feature only (no model weights required)::

    python scripts/c3_demo.py --synthetic --database local_models/demo.db

Real inference (weights and an authorised sample are local only)::

    python scripts/c3_demo.py \
        --checkpoint /path/to/last.pt \
        --detector local_models/det_500m.onnx \
        --image /path/to/face.jpg \
        --database local_models/demo.db \
        --name demo-user

The script never prints the full embedding and never stores the photo.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from feature_store import SQLiteFeatureStore  # noqa: E402
from inference import FaceRecognizer  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, help="SQLite database path")
    parser.add_argument("--name", default="demo-user", help="identity display name")
    parser.add_argument("--synthetic", action="store_true", help="use a synthetic embedding")
    parser.add_argument("--checkpoint", help="ArcFace v2 checkpoint path")
    parser.add_argument("--detector", help="SCRFD KPS ONNX model path")
    parser.add_argument("--image", help="input face image")
    parser.add_argument("--device", default="cpu", help="cpu or cuda[:index]")
    parser.add_argument(
        "--face-selection",
        default="single",
        choices=("single", "largest", "highest_score"),
    )
    args = parser.parse_args()
    if not args.synthetic:
        missing = [
            name
            for name in ("checkpoint", "detector", "image")
            if getattr(args, name) is None
        ]
        if missing:
            parser.error(
                "real mode requires " + ", ".join("--" + name for name in missing)
            )
    return args


def _synthetic_embedding() -> tuple[np.ndarray, str, str]:
    rng = np.random.default_rng(2026)
    vector = rng.normal(size=512).astype(np.float32)
    vector /= np.linalg.norm(vector)
    fingerprint = hashlib.sha256(b"synthetic-c3-demo").hexdigest()
    return vector, fingerprint, "c3-v1-synthetic"


def main() -> int:
    args = _parse_args()
    database = Path(args.database)
    print(f"database={database.name}")
    print(f"mode={'synthetic' if args.synthetic else 'real'}")

    recognizer = None
    try:
        if args.synthetic:
            embedding, fingerprint, extractor_version = _synthetic_embedding()
            source_label = None
        else:
            recognizer = FaceRecognizer(
                checkpoint_path=args.checkpoint,
                detector_model_path=args.detector,
                device=args.device,
            )
            result = recognizer.extract_from_image(
                args.image, face_selection=args.face_selection
            )
            embedding = result.embedding
            fingerprint = result.checkpoint_meta.sha256
            extractor_version = result.checkpoint_meta.extractor_version
            source_label = Path(args.image).name
            print(f"aligned_image={result.aligned_image.size}")
            print(f"det_score={result.det_score:.4f}")

        with SQLiteFeatureStore(database) as store:
            identity_id = store.create_identity(args.name)
            feature_id = store.add_feature(
                identity_id,
                embedding,
                checkpoint_sha256=fingerprint,
                extractor_version=extractor_version,
                checkpoint_format_version=2,
                source_label=source_label,
            )

        with SQLiteFeatureStore(database) as store:
            identity = store.get_identity(identity_id)
            feature = store.get_feature(feature_id)
            readback = feature.embedding

        print(f"identity_id={identity.identity_id}")
        print(f"identity_name={identity.name}")
        print(f"feature_id={feature.feature_id}")
        print(f"embedding_shape={readback.shape}")
        print(f"embedding_norm={float(np.linalg.norm(readback)):.6f}")
        print(f"checkpoint_sha256_prefix={feature.checkpoint_sha256[:12]}")
        print(f"extractor_version={feature.extractor_version}")
        return 0
    finally:
        if recognizer is not None:
            recognizer.close()


if __name__ == "__main__":
    raise SystemExit(main())
