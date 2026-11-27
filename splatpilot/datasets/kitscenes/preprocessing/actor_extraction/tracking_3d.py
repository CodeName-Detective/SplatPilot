"""World-frame constant-velocity tracking of 3D observations across cameras (part of the `improved` extraction preset).

Replaces, when ``Tracking3DConfig.mode == "world_cv"``, the per-camera segment
split and the same-camera mutual-best linking.  Observations of every camera
are processed frame by frame in world0:

* each active track (last observation at most ``max_gap`` frames old) predicts
  its position with the median of its last ``velocity_window`` per-frame steps;
* per camera, observations are assigned to tracks by the Hungarian algorithm on
  the xy distance to the prediction, gated by ``gate_base_m + gate_per_frame_m * gap * min(1, speed / gate_speed_ref)``
  (a stationary track keeps the base gate over any gap, so parked cars along a street are not chained; a track with a single
  observation uses the wider ``gate_unknown_speed_m`` so that fast traffic reaches its second observation);
  an observation that continues the track's last 2D tracklet of that camera has
  its cost multiplied by ``same_track_bonus``;
* a track already holding a primary observation in the frame (other camera)
  records the new one as a *secondary* observation when it lies within
  ``secondary_merge_m`` of the primary; otherwise the observation is unmatched;
* unmatched observations start tracks; among several cameras the larger
  cluster becomes the primary observation of the frame;
* finished tracks are split where consecutive primary observations step more
  than ``max_step_per_frame`` metres per frame (safety net, legacy constant).

Each track is emitted as one segment record with the legacy segment fields
(``camera`` joins the contributing cameras with ``+``) plus
``secondary_observations`` when any exist, so candidates, inventory, export and
the admission metric work unchanged.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import Tracking3DConfig
from .segments import trajectory_metrics
from .tracklets import motion_statistics

UNMATCHED = 1e9


class _Track:
    __slots__ = ("track_id", "primary", "secondary", "last_2d", "frames_seen")

    def __init__(self, track_id: int):
        self.track_id = track_id
        self.primary: list[dict] = []
        self.secondary: list[dict] = []
        self.last_2d: dict[str, int] = {}        # camera -> 2D track id of the last observation from that camera
        self.frames_seen: dict[int, dict] = {}   # frame -> primary observation

    @property
    def last(self) -> dict:
        return self.primary[-1]

    def velocity(self, window: int) -> np.ndarray:
        if len(self.primary) < 2:
            return np.zeros(2)
        tail = self.primary[-(window + 1):]
        centers = np.array([o["center_world0"][:2] for o in tail], dtype=np.float64)
        frames = np.array([o["frame"] for o in tail], dtype=np.float64)
        steps = np.diff(centers, axis=0) / np.diff(frames)[:, None]
        return np.median(steps, axis=0)

    def predict(self, frame: int, window: int) -> np.ndarray:
        last = np.asarray(self.last["center_world0"][:2], dtype=np.float64)
        return last + self.velocity(window) * (frame - self.last["frame"])


def track_world_cv(observations: list[dict], track2d_of, config: Tracking3DConfig) -> list[dict]:
    """``track2d_of(record) -> int`` gives the 2D track id of an observation within its camera."""
    by_frame: dict[int, dict[str, list[dict]]] = {}
    for o in observations:
        by_frame.setdefault(int(o["frame"]), {}).setdefault(o["camera"], []).append(o)
    tracks: list[_Track] = []
    for frame in sorted(by_frame):
        active = [t for t in tracks if 0 <= frame - t.last["frame"] <= config.max_gap]
        for camera in sorted(by_frame[frame]):
            dets = sorted(by_frame[frame][camera], key=lambda o: o["seamseg_id"])
            if active and dets:
                cost = np.full((len(active), len(dets)), UNMATCHED)
                for i, t in enumerate(active):
                    gap = frame - t.last["frame"]
                    pred = t.predict(frame, config.velocity_window)
                    if len(t.primary) < 2:   # speed unknown: wide base gate so that fast traffic reaches its second observation
                        gate = config.gate_unknown_speed_m + config.gate_per_frame_m * gap
                    else:
                        speed = float(np.linalg.norm(t.velocity(config.velocity_window)))
                        gate = config.gate_base_m + config.gate_per_frame_m * gap * min(1.0, speed / max(config.gate_speed_ref, 1e-6))
                    for j, d in enumerate(dets):
                        dist = float(np.linalg.norm(np.asarray(d["center_world0"][:2]) - pred))
                        if dist <= gate:
                            value = dist
                            if t.last_2d.get(camera) == track2d_of(d):
                                value *= config.same_track_bonus
                            cost[i, j] = value
                rows, cols = linear_sum_assignment(cost)
                matched = {int(j): active[int(i)] for i, j in zip(rows, cols) if cost[i, j] < UNMATCHED}
            else:
                matched = {}
            for j, d in enumerate(dets):
                t = matched.get(j)
                if t is None:
                    t = _Track(len(tracks)); tracks.append(t); active.append(t)
                    t.primary.append(d); t.frames_seen[frame] = d; t.last_2d[camera] = track2d_of(d)
                    continue
                current = t.frames_seen.get(frame)
                if current is None:
                    t.primary.append(d); t.frames_seen[frame] = d; t.last_2d[camera] = track2d_of(d)
                    continue
                # same object seen by another camera in this frame: keep the larger cluster as primary
                dist = float(np.linalg.norm(np.asarray(d["center_world0"][:2]) - np.asarray(current["center_world0"][:2])))
                if dist > config.secondary_merge_m:
                    n = _Track(len(tracks)); tracks.append(n); active.append(n)
                    n.primary.append(d); n.frames_seen[frame] = d; n.last_2d[camera] = track2d_of(d)
                    continue
                if d["cluster_points"] > current["cluster_points"]:
                    t.primary[t.primary.index(current)] = d; t.frames_seen[frame] = d; t.secondary.append(current)
                else:
                    t.secondary.append(d)
                t.last_2d[camera] = track2d_of(d)
    segments = []
    pieces: list[tuple[int, list[dict], list[dict]]] = []
    for t in tracks:
        obs = sorted(t.primary, key=lambda o: (o["frame"], o["camera"], o["seamseg_id"]))
        groups = [[obs[0]]]
        for a, b in zip(obs, obs[1:]):
            step = float(np.linalg.norm(np.asarray(b["center_world0"][:2]) - np.asarray(a["center_world0"][:2]))) / max(1, b["frame"] - a["frame"])
            (groups.append([b]) if step > config.max_step_per_frame else groups[-1].append(b))
        for group in groups:
            frames = {o["frame"] for o in group}
            pieces.append((t.track_id, group, [o for o in t.secondary if o["frame"] in frames]))
    for segment_id, (track_id, obs, secondary) in enumerate(pieces):
        cameras = sorted({o["camera"] for o in obs} | {o["camera"] for o in secondary})
        segment = {
            "segment_id": segment_id,
            "source_3d_track": track_id,
            "camera": "+".join(cameras),
            "source_track_id": track2d_of(obs[0]),
            "source_segment_index": 0,
            "first_frame": obs[0]["frame"],
            "last_frame": obs[-1]["frame"],
            "n_obs": len(obs),
            **trajectory_metrics(obs),
            "median_cluster_points": float(np.median([o["cluster_points"] for o in obs])),
            "plausible_fraction": float(np.mean([o["plausible"] for o in obs])),
            **motion_statistics(obs),
            "observations": obs,
        }
        if secondary:
            segment["secondary_observations"] = sorted(secondary, key=lambda o: (o["frame"], o["camera"], o["seamseg_id"]))
        segments.append(segment)
    return segments
