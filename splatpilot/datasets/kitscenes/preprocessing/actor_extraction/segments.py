"""Trajectory segments (exact split rule): a tracklet is cut between two consecutive
3D observations when the world0 displacement per frame exceeds ``max_step_per_frame``.

Segment ids are assigned in tracklet order, then split order.  Fields:
``segment_id, camera, source_track_id, source_segment_index, first_frame,
last_frame, n_obs, displacement_m, path_length_m, median_cluster_points,
plausible_fraction, motion_median, motion_p90, motion_max, observations``.
"""

from __future__ import annotations

import numpy as np

from .config import SegmentConfig
from .tracklets import motion_statistics


def trajectory_metrics(observations: list[dict]) -> dict:
    centers = np.array([o["center_world0"] for o in observations], dtype=np.float64)
    path = float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum()) if len(centers) > 1 else 0.0
    return {
        "displacement_m": float(np.linalg.norm(centers[-1] - centers[0])),
        "path_length_m": path,
    }


def split_observations(observations: list[dict], config: SegmentConfig) -> list[list[dict]]:
    groups: list[list[dict]] = [[observations[0]]]
    for previous, current in zip(observations, observations[1:]):
        step = np.linalg.norm(np.asarray(current["center_world0"]) - np.asarray(previous["center_world0"]))
        gap = current["frame"] - previous["frame"]
        if step / gap > config.max_step_per_frame:
            groups.append([current])
        else:
            groups[-1].append(current)
    return groups


def build_segments(tracklets: list[dict], config: SegmentConfig) -> list[dict]:
    segments = []
    for tracklet in tracklets:
        for index, group in enumerate(split_observations(tracklet["observations"], config)):
            segments.append({
                "segment_id": len(segments),
                "camera": tracklet["camera"],
                "source_track_id": tracklet["track_id"],
                "source_segment_index": index,
                "first_frame": group[0]["frame"],
                "last_frame": group[-1]["frame"],
                "n_obs": len(group),
                **trajectory_metrics(group),
                "median_cluster_points": float(np.median([o["cluster_points"] for o in group])),
                "plausible_fraction": float(np.mean([o["plausible"] for o in group])),
                **motion_statistics(group),
                "observations": group,
            })
    return segments
