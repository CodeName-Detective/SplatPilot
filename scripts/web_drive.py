#!/usr/bin/env python3
"""Launch the browser driving client (same as ``splatpilot web``)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Browser driving client for renderer assets (WASD, live render stream)")
    parser.add_argument("--asset-root", action="append", default=[], help="asset root to scan; repeatable")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--gpu", help="physical GPU index (sets CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--view", default="front_camera", help="initial view: a camera name, 'cockpit' or 'surround'")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
    except ImportError as exc:
        parser.error(f"the web client needs the optional web dependencies ({exc.name} is missing): "
                     "python -m pip install -e '.[web]'")
    from splatpilot.web.catalog import default_asset_roots
    from splatpilot.web.server import run_server

    run_server(
        default_asset_roots(args.asset_root), host=args.host, port=args.port, device=args.device,
        jpeg_quality=args.jpeg_quality, default_view=args.view, log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
