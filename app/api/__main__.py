"""Run the local Web API with uvicorn.

Examples::

    python -m app.api                     # 127.0.0.1:8000 (local mode)
    python -m app.api --host 0.0.0.0      # LAN mode (requires ARCFACE_WEB_TOKEN)
    python -m app.api --reload            # development

This is not the final R4 startup script; R4 will add Windows-friendly scripts.
"""

from __future__ import annotations

import argparse

import uvicorn


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ArcFace-Reproduction Web API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--reload", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    uvicorn.run(
        "app.api.main:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
