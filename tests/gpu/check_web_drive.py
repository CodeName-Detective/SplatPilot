#!/usr/bin/env python3
"""Explicit opt-in GPU check of the browser drive session on a real renderer asset; not collected by the unit suite.

Loads the asset through ``DriveSession`` exactly as the web server does, drives a scripted W / W+A / S sequence,
switches views, and reports load time, render/loop FPS per view and JPEG sizes. Writes the last frame of each view
as JPEG next to --out (default: /tmp/splatpilot_web_check_<view>.jpg).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from splatpilot.web.session import DriveSession


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("asset", type=Path)
    parser.add_argument("--frames", type=int, default=40)
    parser.add_argument("--views", default="front_camera,surround")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=Path("/tmp/splatpilot_web_check"))
    args = parser.parse_args()

    session = DriveSession(args.asset, device=args.device, end_policy="loop")
    started = time.perf_counter()
    session.load()
    print(f"scene={session.scene_id} load={time.perf_counter() - started:.1f}s views={session.available_views()} actors={len(session.asset.actor_ids)}")
    script = [("w", 15), ("wa", 10), ("w", 5), ("s", 10)]
    for view in args.views.split(","):
        session.set_view(view)
        render_fps, sizes = [], []
        frames_done = 0
        for keys, count in script:
            session.set_keys(keys)
            for _ in range(count):
                if frames_done >= args.frames:
                    break
                assert session.step_once(0.1)
                frame = session.latest_frame
                render_fps.append(frame.telemetry["render_fps"])
                sizes.append(len(frame.jpeg))
                frames_done += 1
        telemetry = session.latest_frame.telemetry
        steady = render_fps[1:] or render_fps
        print(
            f"  {view:14s} frames={frames_done} render_fps(mean/min)={sum(steady) / len(steady):.1f}/{min(steady):.1f} "
            f"jpeg_kB(mean)={sum(sizes) / len(sizes) / 1024:.0f} speed={telemetry['speed_kph']} km/h "
            f"pos={telemetry['position']} scene_time={telemetry['scene_time']} gpu_mb={telemetry['gpu_memory_mb']}"
        )
        out = args.out.with_name(f"{args.out.name}_{view}.jpg")
        out.write_bytes(session.latest_frame.jpeg)
        print(f"  wrote {out}")
        session.request_reset()
        session.step_once(0.1)
    session.close()
    print("WEB DRIVE CHECK OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
