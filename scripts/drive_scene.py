#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from splatpilot.interactive.app import run_drive


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactively drive a camera through a renderer asset")
    parser.add_argument("--renderer_asset", "--asset", dest="asset", required=True)
    parser.add_argument("--camera", default="front_camera")
    parser.add_argument("--view", choices=("front", "surround"), default="front")
    parser.add_argument("--timestamp", type=float)
    parser.add_argument("--end-policy", choices=("clamp", "loop", "stop"), default="clamp")
    parser.add_argument("--headless", action="store_true", help="run a deterministic scripted demonstration")
    parser.add_argument("--script", default="w:20,wa:15,w:10,wd:15,w:10,s:10")
    parser.add_argument("--fixed-dt", type=float, default=0.1)
    parser.add_argument("--record")
    parser.add_argument("--screenshot")
    args = parser.parse_args()
    summary = run_drive(
        args.asset,
        camera_name=args.camera,
        view=args.view,
        timestamp=args.timestamp,
        end_policy=args.end_policy,
        headless=args.headless,
        script=args.script,
        fixed_dt=args.fixed_dt,
        record=args.record,
        screenshot=args.screenshot,
    )
    print(
        f"Drive ended: frames={summary['frames']} "
        f"average_render_fps={summary['average_render_fps']:.2f} "
        f"steady_average_render_fps={summary['steady_average_render_fps']:.2f} "
        f"median_render_fps={summary['median_render_fps']:.2f}"
        f" per_camera_latency_ms={summary['per_camera_average_latency'] * 1000:.2f}"
        f" compositor_ms={summary['average_compositor_seconds'] * 1000:.2f}"
        f" view={summary['view']}"
    )


if __name__ == "__main__":
    main()
