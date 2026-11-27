"""Optional diagnostics: projected actor-inventory coverage versus independent dynamic masks.

Nothing here is required by the build.  Given the inventory removal boxes and
a camera, :func:`project_boxes_to_mask` rasterizes the boxes into a per-pixel
coverage mask; :func:`compare_dynamic_masks` scores that coverage against an
independently produced dynamic-object mask (for example externally generated dynamic
masks or a future panoptic backend) to expose missed vehicles, overly broad
boxes, static leakage and false-positive inventory actors.
"""

from __future__ import annotations

import numpy as np

from ..actors import make_box_vertices
from .geometry import intrinsic_matrix, project_to_camera


def project_boxes_to_mask(
    boxes: list[tuple[np.ndarray, np.ndarray]],
    *,
    T_world_to_base: np.ndarray,
    camera_calibration: dict,
    image_hw: tuple[int, int],
    min_depth: float = 0.1,
) -> np.ndarray:
    """Rasterize world-frame boxes ``(T_obj_world 4x4, size [l, w, h])`` into a boolean image mask.

    Each box is projected through its eight corners; the convex hull of the
    visible corners is filled.  Boxes entirely behind the camera are skipped.
    """
    import cv2

    height, width = image_hw
    mask = np.zeros((height, width), dtype=np.uint8)
    K = intrinsic_matrix(camera_calibration)
    T_cam_to_base = np.asarray(camera_calibration["T_to_reference"], dtype=np.float64)
    for T_obj_world, size in boxes:
        corners_local = make_box_vertices(size)
        corners_world = (np.asarray(T_obj_world)[:3, :3] @ corners_local.T).T + np.asarray(T_obj_world)[:3, 3]
        corners_base = (np.asarray(T_world_to_base)[:3, :3] @ corners_world.T).T + np.asarray(T_world_to_base)[:3, 3]
        uv, _, in_front = project_to_camera(corners_base, T_cam_to_base, K, min_depth=min_depth)
        if in_front.sum() < 3:
            continue
        pts = np.round(uv[in_front]).astype(np.int32)
        hull = cv2.convexHull(pts.reshape(-1, 1, 2))
        cv2.fillConvexPoly(mask, hull, 1)
    return mask.astype(bool)


def compare_dynamic_masks(coverage: np.ndarray, dynamic: np.ndarray) -> dict:
    """Precision/recall style comparison of projected coverage against a dynamic mask.

    ``missed`` pixels are dynamic but uncovered (possible missed vehicles or
    static leakage); ``excess`` pixels are covered but not dynamic (overly
    broad boxes or false-positive inventory actors).
    """
    coverage = np.asarray(coverage, dtype=bool)
    dynamic = np.asarray(dynamic, dtype=bool)
    if coverage.shape != dynamic.shape:
        raise ValueError(f"mask shapes differ: {coverage.shape} vs {dynamic.shape}")
    intersection = int((coverage & dynamic).sum())
    union = int((coverage | dynamic).sum())
    return {
        "coverage_pixels": int(coverage.sum()),
        "dynamic_pixels": int(dynamic.sum()),
        "intersection": intersection,
        "iou": intersection / union if union else 1.0,
        "precision": intersection / int(coverage.sum()) if coverage.any() else 1.0,
        "recall": intersection / int(dynamic.sum()) if dynamic.any() else 1.0,
        "missed": int((dynamic & ~coverage).sum()),
        "excess": int((coverage & ~dynamic).sum()),
    }
