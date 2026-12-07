"""Stage C4 demo: 1:1 verification and 1:N identity search.

Examples
--------
Verify two images (threshold is always supplied by the caller)::

    python scripts/c4_demo.py verify \
        --image-a /path/a.jpg --image-b /path/b.jpg \
        --checkpoint /path/last.pt --detector /path/det_500m.onnx \
        --threshold 0.42

Search a local feature database::

    python scripts/c4_demo.py search \
        --image /path/query.jpg \
        --checkpoint /path/last.pt --detector /path/det_500m.onnx \
        --database /path/features.db \
        --top-k 5 --threshold 0.42

The threshold is an example placeholder, not a calibrated deployment value.
No embedding or photo is printed or written by this script.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from face_pipeline import FacePipelineError  # noqa: E402
from feature_store import FeatureStoreError, SQLiteFeatureStore  # noqa: E402
from inference import FaceRecognizer, InferenceError  # noqa: E402
from recognition import (  # noqa: E402
    FaceSearcher,
    FaceVerifier,
    RecognitionError,
)

_FACE_SELECTIONS = ("single", "largest", "highest_score")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="C4 verification / search demo")
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--checkpoint", required=True, help="ArcFace v2 checkpoint")
    common.add_argument("--detector", required=True, help="SCRFD KPS ONNX model")
    common.add_argument("--device", default="cpu", help="cpu or cuda[:index]")
    common.add_argument(
        "--face-selection",
        default="single",
        choices=_FACE_SELECTIONS,
    )

    verify = subparsers.add_parser("verify", parents=[common])
    verify.add_argument("--image-a", required=True)
    verify.add_argument("--image-b", required=True)
    verify.add_argument("--threshold", required=True, type=float)

    search = subparsers.add_parser("search", parents=[common])
    search.add_argument("--image", required=True)
    search.add_argument("--database", required=True)
    search.add_argument("--top-k", default=5, type=int)
    search.add_argument("--threshold", required=True, type=float)
    search.add_argument("--skip-incompatible", action="store_true")
    return parser


def _print_verify(result) -> None:
    print("mode=verify")
    print(f"similarity={result.similarity:.6f}")
    print(f"threshold={result.threshold:.6f}")
    print(f"is_match={result.is_match}")
    print(f"checkpoint_sha256_prefix={result.checkpoint_sha256[:12]}")
    print(f"checkpoint_format_version={result.checkpoint_format_version}")
    print(f"extractor_version={result.extractor_version}")


def _print_search(result) -> None:
    print("mode=search")
    print(f"status={result.status}")
    print(f"threshold={result.threshold:.6f}")
    print(f"top_k={result.top_k}")
    print(f"total_features={result.total_features}")
    print(f"compatible_features={result.compatible_features}")
    print(f"skipped_incompatible={result.skipped_incompatible}")
    print(f"checkpoint_sha256_prefix={result.checkpoint_sha256[:12]}")
    print(f"checkpoint_format_version={result.checkpoint_format_version}")
    print(f"extractor_version={result.extractor_version}")
    for rank, match in enumerate(result.matches, start=1):
        print(
            f"rank={rank} identity_id={match.identity_id} "
            f"identity_name={match.identity_name} "
            f"score={match.score:.6f} sample_count={match.sample_count}"
        )
    if result.best_match is None:
        print("best_match=none")
    else:
        print(
            f"best_match={result.best_match.identity_id} "
            f"score={result.best_match.score:.6f}"
        )
    for reason in result.skip_reasons:
        print(f"skip: {reason}")


def main() -> int:
    args = _build_parser().parse_args()
    recognizer = None
    try:
        recognizer = FaceRecognizer(
            checkpoint_path=args.checkpoint,
            detector_model_path=args.detector,
            device=args.device,
        )
        if args.command == "verify":
            result = FaceVerifier(recognizer).verify_images(
                args.image_a,
                args.image_b,
                threshold=args.threshold,
                face_selection=args.face_selection,
            )
            _print_verify(result)
        else:
            with SQLiteFeatureStore(args.database) as store:
                result = FaceSearcher(recognizer, store).search_image(
                    args.image,
                    top_k=args.top_k,
                    threshold=args.threshold,
                    skip_incompatible=args.skip_incompatible,
                    face_selection=args.face_selection,
                )
            _print_search(result)
        return 0
    except (
        RecognitionError,
        FacePipelineError,
        InferenceError,
        FeatureStoreError,
    ) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        if recognizer is not None:
            recognizer.close()


if __name__ == "__main__":
    raise SystemExit(main())
