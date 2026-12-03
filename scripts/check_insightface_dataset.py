"""Integrity check for the InsightFace ``faces_webface_112x112`` bundle.

Usage::

    python scripts/check_insightface_dataset.py \
        --root <path>/faces_webface_112x112 \
        --scan boundary --sample 512 --json report.json

Reads only; never downloads, never writes into the dataset directory.  The
default exit code is 0 when no structural problem was found and 1 otherwise,
so it can be used as a gate before training starts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.integrity import (  # noqa: E402
    RecordBundleReport,
    VerificationReport,
    inspect_record_bundle,
    inspect_verification_bins,
)
from data_pipeline.manifest import DataPipelineError  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        required=True,
        help="directory holding train.rec / train.idx / train.lst and the .bin sets",
    )
    parser.add_argument(
        "--scan",
        choices=("boundary", "sample"),
        default="boundary",
        help="'boundary' walks every record header (slow but complete), "
        "'sample' only probes a few anchors (default: boundary)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=512,
        help="number of records / faces to decode (default: 512)",
    )
    parser.add_argument("--seed", type=int, default=42, help="sampling seed")
    parser.add_argument(
        "--json",
        default=None,
        help="optional path for the machine-readable report",
    )
    parser.add_argument(
        "--skip-verification",
        action="store_true",
        help="only inspect the training bundle",
    )
    return parser.parse_args(argv)


def _print_record_report(report: RecordBundleReport) -> None:
    print("=== training bundle (train.rec / train.idx / train.lst) ===")
    rows = [
        ("rec / idx / lst bytes", f"{report.rec_bytes} / {report.idx_bytes} / {report.lst_bytes}"),
        ("index records", str(report.index_entries)),
        ("listing rows", str(report.lst_rows)),
        ("annotated listing rows", str(report.lst_annotated_rows)),
        ("identities", str(report.identities)),
        ("labels match frozen mapping", str(report.labels_match_mapping)),
        ("image records", f"{report.image_records} ({report.header_scan})"),
        ("placeholder records", str(report.placeholder_records)),
        ("rec/lst alignment", str(report.alignment_ok)),
        ("per-identity images min/median/max",
         f"{report.per_identity_min} / {report.per_identity_median} / {report.per_identity_max}"),
        ("decode sampled", str(report.decode_sampled)),
        ("decode ok", str(report.decode_ok)),
        ("decode failed", str(report.decode_failed)),
        ("decode success rate", f"{report.decode_rate_pct}%"),
        ("decoded sizes", ", ".join(f"{k}={v}" for k, v in report.image_sizes.items()) or "-"),
        ("class_to_idx sha256", report.class_to_idx_sha256 or "-"),
    ]
    for key, value in rows:
        print(f"  {key:<32} {value}")


def _print_verification_reports(reports: Sequence[VerificationReport]) -> None:
    print()
    print("=== verification sets (.bin) ===")
    print(
        f"  {'file':<16}{'images':>8}{'pairs':>8}{'decoded':>10}{'rate':>9}  problems"
    )
    for report in reports:
        rate = "-" if report.decode_rate_pct is None else f"{report.decode_rate_pct}%"
        decoded = f"{report.decode_ok}/{report.decode_sampled}"
        problems = "; ".join(report.problems) if report.problems else "-"
        print(
            f"  {report.name:<16}{report.images:>8}{report.pairs:>8}"
            f"{decoded:>10}{rate:>9}  {problems}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        record_report = inspect_record_bundle(
            args.root, sample=args.sample, scan=args.scan, seed=args.seed
        )
    except (DataPipelineError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    _print_record_report(record_report)

    verification_reports: list[VerificationReport] = []
    if not args.skip_verification:
        try:
            verification_reports = inspect_verification_bins(
                args.root, sample=args.sample, seed=args.seed
            )
        except (DataPipelineError, FileNotFoundError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        _print_verification_reports(verification_reports)

    problems = list(record_report.problems)
    for report in verification_reports:
        problems.extend(report.problems)

    print()
    if problems:
        print(f"RESULT: {len(problems)} problem(s) found")
        for problem in problems:
            print(f"  - {problem}")
    else:
        print("RESULT: no structural problem found")

    if args.json:
        payload = {
            "training": record_report.to_dict(),
            "verification": [report.to_dict() for report in verification_reports],
            "problems": problems,
        }
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"report written to {out}")

    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
