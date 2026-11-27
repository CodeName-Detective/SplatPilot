"""Per-camera 2D tracking of SeamSeg car instances (reproduces Scene 1 exactly).

Recovered rule (all 98 frame transitions and all 103 tracks of Scene 1):

* every detection of the car class becomes an observation (no score filter);
* a track is matchable while its last observation is at most ``max_frame_gap``
  frames old;
* a track/detection pair is admissible when the centre distance divided by
  the larger of the two box diagonals is ``<= gate_center_distance``;
* admissible pairs are assigned by the Hungarian algorithm on
  ``(1 - IoU) + distance_weight * normalized centre distance``;
* unmatched detections start new tracks; track ids are allocated in creation
  order, detections are processed in ascending instance id.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import Tracking2DConfig
from .instances import Detection

UNMATCHED = 1e6


def box_iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def normalized_center_distance(a: Detection, b: Detection) -> float:
    return float(np.linalg.norm(a.center - b.center) / max(a.diagonal, b.diagonal))


@dataclass
class Track2D:
    track_id: int
    camera: str
    class_id: int
    observations: list[Detection] = field(default_factory=list)

    @property
    def last(self) -> Detection:
        return self.observations[-1]

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id, "camera": self.camera, "class": self.class_id,
            "observations": [
                {"frame": o.frame, "local_id": o.local_id, "bbox": list(o.bbox), "score": o.score, "mask_rle": o.mask_rle}
                for o in self.observations
            ],
        }


def association_cost(track_detection: Detection, detection: Detection, config: Tracking2DConfig) -> float | None:
    """Cost of matching, or ``None`` when the pair fails the gate."""
    distance = normalized_center_distance(track_detection, detection)
    if distance > config.gate_center_distance:
        return None
    return (1.0 - box_iou(track_detection.bbox, detection.bbox)) + config.distance_weight * distance


def assign(tracks: list[Track2D], detections: list[Detection], frame: int, config: Tracking2DConfig) -> dict[int, Track2D]:
    """Hungarian assignment of detections (by index) to matchable tracks."""
    active = [t for t in tracks if 1 <= frame - t.last.frame <= config.max_frame_gap]
    if not active or not detections:
        return {}
    cost = np.full((len(active), len(detections)), UNMATCHED)
    for i, track in enumerate(active):
        for j, detection in enumerate(detections):
            value = association_cost(track.last, detection, config)
            if value is not None:
                cost[i, j] = value
    rows, cols = linear_sum_assignment(cost)
    return {int(j): active[int(i)] for i, j in zip(rows, cols) if cost[i, j] < UNMATCHED}


def track_camera(detections_by_frame: dict[int, list[Detection]], camera: str, config: Tracking2DConfig) -> list[Track2D]:
    tracks: list[Track2D] = []
    for frame in sorted(detections_by_frame):
        detections = sorted(detections_by_frame[frame], key=lambda det: det.local_id)
        if any(det.frame != frame or det.camera != camera for det in detections):
            raise ValueError("detections are tagged with a different frame or camera")
        matched = assign(tracks, detections, frame, config)
        for j, detection in enumerate(detections):
            track = matched.get(j)
            if track is None:
                track = Track2D(len(tracks), camera, detection.class_id)
                tracks.append(track)
            track.observations.append(detection)
    return tracks
