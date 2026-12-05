"""Evaluate a checkpoint on the six verification sets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.verification import SIX_BINS  # noqa: E402
from evaluation import evaluate_bin, load_model_from_checkpoint  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="v2 checkpoint (.pt)")
    parser.add_argument(
        "--bins-dir",
        required=True,
        help="directory containing lfw.bin / agedb_30.bin / ...",
    )
    parser.add_argument("--device", default="cuda", help="cuda | cpu | cuda:<index>")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument(
        "--only",
        default=None,
        help="comma separated subset, e.g. lfw,agedb_30",
    )
    parser.add_argument("--json", default=None, help="optional JSON output path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bins_dir = Path(args.bins_dir)
    names = SIX_BINS if not args.only else tuple(
        part.strip() for part in args.only.split(",") if part.strip()
    )

    model, meta = load_model_from_checkpoint(args.checkpoint, device=args.device)

    print(f"checkpoint : {args.checkpoint}")
    print(
        "weights    : epoch={epoch} step={global_step} samples={samples_seen}".format(
            **{k: meta.get(k) for k in ("epoch", "global_step", "samples_seen")}
        )
    )
    print(f"device     : {args.device} | batch_size: {args.batch_size}")
    print()
    print(f"{'set':<12}{'pairs':>7}{'mean acc':>10}{'std':>8}{'min':>8}{'max':>8}")

    results = {}
    for name in names:
        path = bins_dir / name
        evaluation = evaluate_bin(
            model,
            path,
            batch_size=args.batch_size,
            device=args.device,
            k=args.folds,
        )
        r = evaluation.result
        print(
            f"{name:<12}{evaluation.num_pairs:>7}"
            f"{r['accuracy_mean']*100:>9.2f}%{r['accuracy_std']*100:>7.2f}%"
            f"{r['accuracy_min']*100:>7.2f}%{r['accuracy_max']*100:>7.2f}%"
        )
        results[name] = {
            "num_images": evaluation.num_images,
            "num_pairs": evaluation.num_pairs,
            "protocol": evaluation.protocol,
            "result": r,
        }

    payload = {"weights": meta, "device": args.device, "results": results}
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\njson written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
