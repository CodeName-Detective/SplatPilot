"""Ego-hull guard: drop SeamSeg detections that are the ego vehicle's own hull.

Motivation (observed on library scenes, about 1 % of extracted training actors): the rear camera sees the ego roof/sensor dome at
the bottom of the image; SeamSeg labels it "car" in some frames, the LiDAR rays through that image region hit the road ~3.6 m
behind the base link, and the cluster therefore sits at a fixed ego-frame position while moving through the world at the ego
speed. It passes the displacement and LiDAR motion tests and becomes a training actor (or an unmodelled "moving" observation).
The canonical KITScenes ego masks (dataset assets, validated by hash in ``ego.py``) identify these pixels exactly.
"""

from __future__ import annotations

import numpy as np

from ...ego import canonical_ego_masks
from ..raw import CAMERAS
from .config import EgoMaskConfig
from .instances import Detection

RAW_TO_CONVERTED = {raw: converted for converted, raw in CAMERAS}


def ego_mask_for_camera(raw_camera: str, expected_hw: tuple[int, int]) -> np.ndarray | None:
    """Canonical ego mask of ``raw_camera`` (e.g. ``camera_ring_rear`` -> ``back_camera``) resampled (nearest) to the camera
    resolution; ``None`` when the camera has no canonical mask."""
    converted = RAW_TO_CONVERTED.get(raw_camera)
    if converted is None:
        return None
    import cv2
    mask = cv2.imread(str(canonical_ego_masks()[converted]), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"unreadable canonical ego mask for {converted}")
    height, width = int(expected_hw[0]), int(expected_hw[1])
    ys = (np.arange(height) * mask.shape[0] / height).astype(np.int64)
    xs = (np.arange(width) * mask.shape[1] / width).astype(np.int64)
    return (mask > 0)[ys][:, xs]


def ego_coverage(detection: Detection, ego_mask: np.ndarray) -> float:
    """Fraction of the detection's instance-mask pixels that lie inside the ego mask (0 for an empty mask)."""
    mask = detection.mask()
    if mask.shape != ego_mask.shape:
        raise ValueError(f"ego mask {ego_mask.shape} does not match the detection mask {mask.shape}")
    n = int(mask.sum())
    return float(np.logical_and(mask, ego_mask).sum() / n) if n else 0.0


def filter_detections(detections: list[Detection], ego_mask: np.ndarray | None, config: EgoMaskConfig) -> tuple[list[Detection], list[dict]]:
    """Kept detections and the records of the dropped ones (frame, local_id, class_id, coverage, bbox)."""
    if not config.enabled or ego_mask is None:
        return list(detections), []
    kept, dropped = [], []
    for d in detections:
        coverage = ego_coverage(d, ego_mask)
        if coverage >= config.max_coverage:
            dropped.append({"frame": int(d.frame), "local_id": int(d.local_id), "class_id": int(d.class_id), "ego_coverage": round(coverage, 3), "bbox": [float(v) for v in d.bbox]})
        else:
            kept.append(d)
    return kept, dropped
