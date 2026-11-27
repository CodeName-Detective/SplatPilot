"""Union of dynamic-removal evidence applied to one LiDAR scan.

Four evidence layers cut points out of the static/ground clouds:

1. exact measured dynamic-cluster points (``actor_extraction/measured_clusters.*``),
2. six-camera SegFormer vehicle clusters (``removal_evidence/segformer_vehicle_clusters.*``),
3. measured actor boxes of the inventory (``provenance == "measured"``),
4. bounded interpolated removal boxes (``provenance == "interpolated_for_static_removal"``).

``dynamic_removal_mask`` returns the union and a per-layer breakdown so the
preparation manifest records what each layer contributed.
"""

from __future__ import annotations

import numpy as np

from .actors import removal_boxes_by_frame  # noqa: F401  (re-exported for callers)
from .raw import points_in_box

BREAKDOWN_KEYS = (
    "removed_union", "removed_by_clusters", "removed_by_measured_boxes", "removed_by_interpolated_boxes",
    "removed_only_clusters", "removed_only_measured_boxes", "removed_only_interpolation",
    "overlap_clusters_measured_boxes", "overlap_clusters_interpolation", "overlap_measured_interpolation",
    # six-camera SegFormer vehicle clusters (layer 2); the "removed_only_*" keys above exclude this layer too
    "removed_by_semantic_clusters", "removed_only_semantic_clusters",
    "overlap_semantic_measured_clusters", "overlap_semantic_measured_boxes", "overlap_semantic_interpolation",
)


def empty_breakdown() -> dict[str, int]:
    return {key: 0 for key in BREAKDOWN_KEYS}


def _rows_mask(rows, n: int, what: str) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    if rows is not None and len(rows):
        rows = np.asarray(rows, dtype=np.int64)
        if rows.min() < 0 or rows.max() >= n:
            raise ValueError(f"{what} rows out of range for a scan of {n} points")
        mask[rows] = True
    return mask


def dynamic_removal_mask(xyz_world: np.ndarray, boxes, cluster_rows: np.ndarray | None,
                         semantic_rows: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, int]]:
    """Return ``(removed, breakdown)`` for one scan.

    ``boxes`` is a sequence of ``(T_obj_world, size_lwh, provenance)``,
    ``cluster_rows`` the LiDAR row indices of the accepted measured clusters of
    this frame and ``semantic_rows`` the rows of the six-camera SegFormer
    vehicle clusters (either ``None`` when that layer is disabled or absent).
    """
    n = len(xyz_world)
    by_clusters = _rows_mask(cluster_rows, n, "measured-cluster")
    by_semantic = _rows_mask(semantic_rows, n, "semantic-cluster")
    measured = np.zeros(n, dtype=bool)
    interpolated = np.zeros(n, dtype=bool)
    for T_obj_world, size_lwh, provenance in boxes:
        inside = points_in_box(xyz_world, T_obj_world, size_lwh)
        if provenance == "measured":
            measured |= inside
        else:
            interpolated |= inside
    union = by_clusters | by_semantic | measured | interpolated
    breakdown = {
        "removed_union": int(union.sum()),
        "removed_by_clusters": int(by_clusters.sum()),
        "removed_by_measured_boxes": int(measured.sum()),
        "removed_by_interpolated_boxes": int(interpolated.sum()),
        "removed_only_clusters": int((by_clusters & ~measured & ~interpolated & ~by_semantic).sum()),
        "removed_only_measured_boxes": int((measured & ~by_clusters & ~interpolated & ~by_semantic).sum()),
        "removed_only_interpolation": int((interpolated & ~by_clusters & ~measured & ~by_semantic).sum()),
        "overlap_clusters_measured_boxes": int((by_clusters & measured).sum()),
        "overlap_clusters_interpolation": int((by_clusters & interpolated).sum()),
        "overlap_measured_interpolation": int((measured & interpolated).sum()),
        "removed_by_semantic_clusters": int(by_semantic.sum()),
        "removed_only_semantic_clusters": int((by_semantic & ~by_clusters & ~measured & ~interpolated).sum()),
        "overlap_semantic_measured_clusters": int((by_semantic & by_clusters).sum()),
        "overlap_semantic_measured_boxes": int((by_semantic & measured).sum()),
        "overlap_semantic_interpolation": int((by_semantic & interpolated).sum()),
    }
    return union, breakdown


def accumulate(total: dict[str, int], breakdown: dict[str, int]) -> None:
    for key in BREAKDOWN_KEYS:
        total[key] = total.get(key, 0) + breakdown[key]
