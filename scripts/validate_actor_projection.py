#!/usr/bin/env python3
"""Project prepared-scene actor boxes into the six converted cameras (inspection only).

Port of the validated ``validate_actor_projection.py`` helper: draws every
``verts``/``dynamics`` box of one raw frame into each camera image and writes a
2x3 mosaic.  It is a manual check for actor annotations, not a build stage.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np

from splatpilot.datasets.kitscenes.preprocessing.metadata import raw_frame_index, read_metadata

EDGES = [(0, 1), (0, 2), (0, 5), (1, 3), (1, 4), (2, 3), (2, 7), (3, 6), (4, 5), (4, 6), (5, 7), (6, 7)]
ORDER_TOP = ("front_left_camera", "front_camera", "front_right_camera")
ORDER_BOTTOM = ("right_camera", "back_camera", "left_camera")


def project(points_world: np.ndarray, c2w: np.ndarray, K: np.ndarray):
    w2c = np.linalg.inv(c2w)
    points_cam = (w2c[:3, :3] @ points_world.T).T + w2c[:3, 3]
    projected = (K[:3, :3] @ points_cam.T).T
    return projected[:, :2] / projected[:, 2:3], points_cam[:, 2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, required=True, help="prepared scene directory")
    parser.add_argument("--frame", type=int, default=None, help="raw frame index (default: first)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    root = args.scene.resolve()
    meta = read_metadata(root)
    verts = {str(k): np.asarray(v, dtype=np.float64) for k, v in meta["verts"].items()}
    frame_index = args.frame if args.frame is not None else raw_frame_index(meta["frames"][0])
    selected = [entry for entry in meta["frames"] if raw_frame_index(entry) == frame_index]
    if len(selected) != 6:
        raise RuntimeError(f"Expected 6 camera entries for frame {frame_index}, found {len(selected)}")
    print(f"===== FRAME {frame_index} =====")
    print("actors:", list(selected[0]["dynamics"].keys()))

    rendered = {}
    for entry in selected:
        image = cv2.imread(str(root / entry["rgb_path"]))
        if image is None:
            raise RuntimeError(f"Could not read {root / entry['rgb_path']}")
        c2w = np.asarray(entry["camtoworld"], dtype=np.float64)
        K = np.asarray(entry["intrinsics"], dtype=np.float64)
        cam_name = Path(entry["rgb_path"]).parent.name
        visible = []
        for actor_id, pose in entry["dynamics"].items():
            if actor_id not in verts:
                continue
            T_obj_world = np.asarray(pose, dtype=np.float64)
            points_world = (T_obj_world[:3, :3] @ verts[actor_id].T).T + T_obj_world[:3, 3]
            uv, depth = project(points_world, c2w, K)
            drawn = False
            for a, b in EDGES:
                if depth[a] <= 0 or depth[b] <= 0:
                    continue
                cv2.line(image, tuple(np.round(uv[a]).astype(int)), tuple(np.round(uv[b]).astype(int)), (0, 255, 0), 2, cv2.LINE_AA)
                drawn = True
            if drawn:
                valid = depth > 0
                center = tuple(np.round(np.mean(uv[valid], axis=0)).astype(int))
                cv2.putText(image, f"ID {actor_id}", center, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
                h, w = image.shape[:2]
                inside = valid & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
                if inside.any():
                    visible.append(actor_id)
        print(f"{cam_name:20s} visible actors: {visible}")
        rendered[cam_name] = cv2.resize(image, (384, 216))

    mosaic = cv2.vconcat([
        cv2.hconcat([rendered[name] for name in ORDER_TOP]),
        cv2.hconcat([rendered[name] for name in ORDER_BOTTOM]),
    ])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), mosaic)
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
