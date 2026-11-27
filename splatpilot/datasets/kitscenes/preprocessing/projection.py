"""Best-view color and semantic assignment shared by the LiDAR and ground builders.

This is the identical per-camera projection loop of the validated
``build_lidar_cloud.py`` and ``build_ground_cloud.py`` scripts.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .metadata import semantic_path_for


def assign_best_view(xyz_h: np.ndarray, entries: list[dict], scene_root: Path):
    """For each HUGSIM-world point pick the camera whose optical axis views it most directly.

    Returns ``(best_color, best_semantic, seen)``; unseen points keep semantic 255.
    """
    n = len(xyz_h)
    best_score = np.full(n, -np.inf, dtype=np.float64)
    best_color = np.zeros((n, 3), dtype=np.uint8)
    best_semantic = np.full(n, 255, dtype=np.uint8)
    seen = np.zeros(n, dtype=bool)

    for entry in entries:
        image_path = scene_root / entry["rgb_path"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        semantic = np.load(semantic_path_for(scene_root, entry["rgb_path"]))

        c2w = np.asarray(entry["camtoworld"], dtype=np.float64)
        w2c = np.linalg.inv(c2w)
        K = np.asarray(entry["intrinsics"], dtype=np.float64)
        xyz_cam = (w2c[:3, :3] @ xyz_h.T).T + w2c[:3, 3]
        depth = xyz_cam[:, 2]
        distance = np.linalg.norm(xyz_cam, axis=1)
        positive = depth > 0.1
        proj = (K[:3, :3] @ xyz_cam.T).T
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = proj[:, :2] / proj[:, 2:3]
        u = np.round(uv[:, 0]).astype(np.int64)
        v = np.round(uv[:, 1]).astype(np.int64)
        H, W = image.shape[:2]
        valid = positive & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not valid.any():
            continue
        score = np.full(n, -np.inf, dtype=np.float64)
        score[valid] = depth[valid] / distance[valid]
        update = valid & (score > best_score)
        idx = np.where(update)[0]
        best_score[idx] = score[idx]
        best_color[idx] = image[v[idx], u[idx]]
        best_semantic[idx] = semantic[v[idx], u[idx]]
        seen[idx] = True
    return best_color, best_semantic, seen
