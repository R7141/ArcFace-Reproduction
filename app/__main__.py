"""Entry point: ``python -m app [--config JSON]``."""

from __future__ import annotations

import argparse


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ArcFace 人脸识别 GUI（Stage C5）"
    )
    parser.add_argument(
        "--config",
        help="可选 JSON 配置文件，预填 Checkpoint / 检测器 / 数据库路径",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="ArcFace GUI C5",
    )
    return parser


def cli(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    from .gui import main

    return main(config_path=args.config)


if __name__ == "__main__":
    raise SystemExit(cli())
