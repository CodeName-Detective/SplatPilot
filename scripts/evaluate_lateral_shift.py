#!/usr/bin/env python3
"""Lateral-shift robustness of one or more renderer assets (see splatpilot/evaluation/lateral_shift.py for the method).

Per asset it writes ``<out>/<scene_id>.json`` (every probe, the acceptance rule, per-camera usable limits and failure
modes), ``<out>/sheets/<scene_id>_front.png`` (front camera at the middle sampled timestamp, every probed shift, labelled
with the diagnostics) and ``<out>/sheets/<scene_id>_cameras.png`` (all six cameras at shifts -3/-2/-1/0/+1/+2/+3 m).
``--summary`` writes a Markdown table over every ``<scene_id>.json`` found in ``--out``.

Examples:
  python scripts/evaluate_lateral_shift.py --asset RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset --out eval/lateral
  python scripts/evaluate_lateral_shift.py --asset <asset> --points <prepared_scene>/points3d.ply --out eval/lateral
  python scripts/evaluate_lateral_shift.py --out eval/lateral --summary eval/lateral/summary.md
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from splatpilot.evaluation.lateral_shift import (
    CAMERAS, DEFAULT_OFFSETS, Acceptance, apply_acceptance, evaluate_scene, failure_modes, save_evaluation,
)

SHEET_OFFSETS = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)


def _label(img: np.ndarray, lines: list[str], ok: bool | None) -> np.ndarray:
    import cv2

    out = img.copy()
    h = 18 * len(lines) + 6
    cv2.rectangle(out, (0, 0), (out.shape[1], h), (0, 0, 0), -1)
    colour = (255, 255, 255) if ok is None else ((80, 220, 80) if ok else (90, 90, 255))
    for i, text in enumerate(lines):
        cv2.putText(out, text, (6, 16 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.48, colour, 1, cv2.LINE_AA)
    return out


def _grid(cells: list[np.ndarray], cols: int) -> np.ndarray:
    import cv2

    h = min(c.shape[0] for c in cells)
    w = min(c.shape[1] for c in cells)
    cells = [cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA) for c in cells]
    while len(cells) % cols:
        cells.append(np.zeros_like(cells[0]))
    return np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])


def write_sheets(result, images: dict, out: Path) -> None:
    import cv2

    rows = {(r["t"], r["camera"], r["offset_m"]): r for r in result.rows}
    t = result.timestamps[len(result.timestamps) // 2]
    tag = result.scene_id
    sheets = out / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    signed = sorted({r["offset_m"] for r in result.rows})
    if "front_camera" in result.cameras:
        cells = []
        for o in signed:
            r = rows[(t, "front_camera", o)]
            verdict = "on path" if o == 0 else ("acceptable" if r["acceptable"] else "NOT acceptable")
            lines = [f"front camera  shift {o:+.1f} m ({'right' if o > 0 else 'left' if o < 0 else 'recorded'})  t={t:.1f}s",
                     f"warp {min(r['warp_psnr'], 99):.1f} dB  sharp {r['sharpness_rel']:.2f}  holes {100 * r['holes']:.1f}%  {verdict}"]
            img = cv2.cvtColor(images[(t, "front_camera", o)], cv2.COLOR_RGB2BGR)
            cells.append(_label(img, lines, None if o == 0 else r["acceptable"]))
        cv2.imwrite(str(sheets / f"{tag}_front.png"), _grid(cells, 3))
    cells = []
    for camera in result.cameras:
        for o in SHEET_OFFSETS:
            if (t, camera, o) not in images:
                continue
            r = rows[(t, camera, o)]
            img = cv2.cvtColor(images[(t, camera, o)], cv2.COLOR_RGB2BGR)
            cells.append(_label(img, [f"{camera.replace('_camera', '')} {o:+.0f} m  warp {min(r['warp_psnr'], 99):.0f} dB"],
                                None if o == 0 else r["acceptable"]))
    if cells:
        cols = len([o for o in SHEET_OFFSETS if (t, result.cameras[0], o) in images])
        cv2.imwrite(str(sheets / f"{tag}_cameras.png"), _grid(cells, cols))


def summarize(out: Path, path: Path) -> None:
    rows = []
    for f in sorted(out.glob("*.json")):
        d = json.loads(f.read_text())
        if "limits" not in d:
            continue
        rows.append(d)
    lines = ["| scene | tested range | front: left strict / typical | front: right strict / typical | "
             "all cameras: left / right (strict, worst camera) | main failure mode |", "|---|---|---|---|---|---|"]
    for d in rows:
        L = d["limits"]
        front = L.get("front_camera", next(iter(L.values())))
        worst_left = min(v["left_m"]["strict"] for v in L.values())
        worst_right = min(v["right_m"]["strict"] for v in L.values())
        modes: dict = {}
        for per_cam in d["failure_modes"].values():
            for k, v in per_cam.items():
                modes[k] = modes.get(k, 0) + v
        main = max(modes, key=modes.get).replace("_", " ") if modes else "none observed"
        lines.append(f"| {d['scene_id']} | ±{max(d['offsets_m']):g} m | {front['left_m']['strict']:g} / {front['left_m']['typical']:g} m | "
                     f"{front['right_m']['strict']:g} / {front['right_m']['typical']:g} m | {worst_left:g} / {worst_right:g} m | {main} |")
    fl = [d["limits"]["front_camera"] for d in rows if "front_camera" in d["limits"]]
    if fl:
        med = lambda key, kind: statistics.median(v[key][kind] for v in fl)
        lines += ["", f"Scenes: {len(rows)}. Front camera, median over scenes: left strict {med('left_m', 'strict'):g} m, "
                      f"typical {med('left_m', 'typical'):g} m; right strict {med('right_m', 'strict'):g} m, typical {med('right_m', 'typical'):g} m."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--asset", action="append", default=[], help="renderer_asset directory (repeatable)")
    parser.add_argument("--points", help="static LiDAR cloud (points3d.ply) for a single --asset (optional)")
    parser.add_argument("--points-root", help="directory holding <scene_id>/points3d.ply for every --asset (optional)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cameras", default=",".join(CAMERAS))
    parser.add_argument("--offsets", default=",".join(f"{o:g}" for o in DEFAULT_OFFSETS), help="positive shifts in metres; both sides are probed")
    parser.add_argument("--n-timestamps", type=int, default=3)
    parser.add_argument("--max-points", type=int, default=2_000_000)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--summary", type=Path, help="write a Markdown summary of every result in --out and exit")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.summary:
        summarize(args.out, args.summary)
        return
    if not args.asset:
        parser.error("--asset is required unless --summary is given")
    if args.points and len(args.asset) != 1:
        parser.error("--points applies to a single --asset; use --points-root for several")

    import torch
    from plyfile import PlyData

    from splatpilot.assets import RendererAsset
    from splatpilot.runtime import WorldRenderer

    rule = Acceptance()
    offsets = [float(x) for x in args.offsets.split(",") if float(x) > 0]
    for asset_path in args.asset:
        asset = RendererAsset.load(asset_path)
        sid = asset.manifest.dataset.scene_id
        target = args.out / f"{sid}.json"
        if args.skip_existing and target.is_file():
            print(f"{sid}: exists, skipped")
            continue
        cloud = None
        ply = Path(args.points) if args.points else (Path(args.points_root) / sid / "points3d.ply" if args.points_root else None)
        if ply is not None:
            if not ply.is_file():
                raise FileNotFoundError(f"LiDAR cloud not found: {ply}")
            v = PlyData.read(str(ply))["vertex"]
            cloud = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
            if len(cloud) > args.max_points:
                cloud = cloud[np.random.default_rng(0).choice(len(cloud), args.max_points, replace=False)]
        renderer = WorldRenderer.from_asset(asset, device=args.device)
        print(f"{sid}: {len(asset.timestamps)} timestamps, LiDAR reference {'yes' if cloud is not None else 'no'}", flush=True)
        result, images = evaluate_scene(asset, renderer, cameras=args.cameras.split(","), offsets=offsets,
                                        n_timestamps=args.n_timestamps, cloud_xyz=cloud, keep_images=True,
                                        log=lambda m: print(m, flush=True))
        limits = apply_acceptance(result, rule)
        modes = failure_modes(result, rule)
        save_evaluation(result, limits, modes, target, rule)
        write_sheets(result, images, args.out)
        f = limits.get("front_camera")
        if f:
            print(f"{sid}: front camera usable left {f['left_m']['strict']:g} m (typical {f['left_m']['typical']:g}), "
                  f"right {f['right_m']['strict']:g} m (typical {f['right_m']['typical']:g})", flush=True)
        del renderer, images
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
