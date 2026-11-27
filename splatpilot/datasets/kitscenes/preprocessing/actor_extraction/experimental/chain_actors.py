"""OFFLINE physical chain -> actor candidate handoff (experimental, diagnostics only).

Starting from a frozen Physical Association V2 report, every physical chain
becomes at most one actor candidate with

* one fused world-space state per frame (anchors over support, reliable
  geometry over partial geometry, robust statistics over blind averaging),
* one whole-chain motion class (``dynamic`` / ``static``) with diagnostic
  subcategories that distinguish true displacement from the centroid drift a
  partially visible vehicle produces,
* a complete per-frame pose trajectory for dynamic chains (measured, fused,
  interpolated across bounded gaps, backfilled from consistent unassigned
  observations, stationary hold),
* one stable rigid geometry from reliable geometry evidence only,
* a stable yaw trajectory without frame-to-frame pi flips,
* six-camera actor masks (projected box refined by the SegFormer vehicle
  semantics) as DIAGNOSTICS.

Nothing here modifies V2, the production actor annotations, the removal
evidence or the trainer.  world0 = ego base frame of the first selected frame
(x forward, y left, z up); HUGSIM = first front-camera frame.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..geometry import rotation_z
from .physical_chains_v2 import ASSOCIATION_SUPPORT, IDENTITY_ANCHOR, QualityConfig, load_nodes_v2

FRAME_DT = 0.1  # KITScenes 10 Hz
MEASURED_ANCHOR = "measured_anchor"
MEASURED_SUPPORT = "measured_support"
FUSED = "fused"
INTERPOLATED = "interpolated"
BACKFILLED = "backfilled"
STATIONARY_HOLD = "stationary_hold"
VEHICLE_CLASSES = (13, 14, 15)


@dataclass(frozen=True)
class HandoffConfig:
    car_prior_lwh: tuple[float, float, float] = (4.5, 1.8, 1.5)  # Cityscapes/KITScenes passenger-car prior when no reliable geometry exists
    reliable_min_points: int = 300          # strong-geometry rule of V2 (plausible, >= 300 pts, axis ratio <= 0.5, depth <= 30 m)
    reliable_max_axis_ratio: float = 0.5
    reliable_max_depth_m: float = 30.0
    border_margin_px: int = 8               # 2D mask touching the image border -> truncated, never geometry evidence
    length_percentile: float = 90.0         # partial views under-estimate length: robust maximum instead of median
    smoothing_half_window: int = 1          # frames, running median of 3 (kills single-frame outliers, keeps short chains' motion)
    min_evidence_frames: int = 5            # fewer measured frames -> motion class flagged "insufficient" (static unless displacement proves motion)
    low_confidence_clamp_lwh: tuple[tuple[float, float], ...] = ((3.8, 5.3), (1.6, 2.1), (1.3, 1.9))  # passenger-car bounds (SeamSeg "car" class), always applied, always flagged
    duplicate_distance_m: float = 2.5       # a chain whose states stay this close to a larger chain's states is a duplicate fragment
    duplicate_min_fraction: float = 0.5
    semantic_footprint_radius_m: float = 3.0  # six-camera removal-evidence points within this of the fused centre refine the footprint
    semantic_footprint_min_points: int = 200
    moving_speed_m_s: float = 2.0           # V2 moving regime speed
    stationary_speed_m_s: float = 0.5       # V2 stationary regime speed
    min_stationary_frames: int = 5          # a stop shorter than this is not a queued interval
    min_moving_intervals: int = 3           # sustained consistent motion must span >= this many consecutive intervals
    heading_consistency_deg: float = 45.0
    displacement_factor: float = 1.25       # dynamic when net displacement > factor * reference length (drift bound = 1 length)
    segment_displacement_factor: float = 0.75  # or when a sustained moving segment displaces > factor * reference length
    max_interpolation_gap: int = 10         # inventory.max_interpolation_gap
    backfill_radius_m: float = 2.0          # unassigned observation must lie within this of the predicted position
    backfill_max_extension: int = 10        # frames beyond the measured span that consistent unassigned evidence may add
    stationary_hold_distance_m: float = 1.0 # gap bounded by two states this close -> hold instead of interpolate
    semantic_dilate_px: int = 2
    semantic_min_fraction: float = 0.25     # refined mask smaller than this fraction of the box hull -> keep the hull (semantic miss)


@dataclass
class ActorState:
    frame: int
    center: list[float]              # world0 xyz
    yaw: float                       # world0 heading (rad), +x forward of the vehicle
    provenance: str
    n_nodes: int = 0
    n_anchor: int = 0
    n_support: int = 0
    n_reliable: int = 0
    cameras: list[str] = field(default_factory=list)
    n_points: int = 0
    footprint_extent_m: float = 0.0  # observed extent along the vehicle axis (5..95 percentile)
    position_sigma_m: float = 0.0    # deterministic uncertainty: unobserved part of the vehicle length / 2 (+ floor)
    yaw_source: str = ""
    quality: str = ""


def _circ_median(angles: np.ndarray) -> float:
    return float(math.atan2(np.median(np.sin(angles)), np.median(np.cos(angles))))


def _wrap(a: float) -> float:
    return float((a + math.pi) % (2 * math.pi) - math.pi)


def _closest_axis(candidate: float, reference: float) -> float:
    """Return ``candidate`` or ``candidate + pi``, whichever is closer to ``reference`` (PCA axis ambiguity)."""
    a, b = _wrap(candidate), _wrap(candidate + math.pi)
    return a if abs(_wrap(a - reference)) <= abs(_wrap(b - reference)) else b


class ChainActorBuilder:
    def __init__(self, extraction_dir: Path, v2_report: dict, image_size_of: dict[str, tuple[int, int]], config: HandoffConfig = HandoffConfig()):
        self.config = config
        nodes, roles, points = load_nodes_v2(extraction_dir, QualityConfig())
        with open(Path(extraction_dir) / "car_3d_observations.json", encoding="utf-8") as handle:
            self.observation_of = {(o["frame"], o["camera"], o["seamseg_id"]): o for o in json.load(handle)}
        self.node_of = {n.key: n for n in nodes}
        self.roles = roles
        self.points = points
        self.image_size_of = image_size_of   # camera -> (height, width) of the raw SeamSeg images
        self.chains = v2_report["chains"]
        in_chain = {(n["frame"], n["camera"], n["seamseg_id"]) for c in self.chains for n in c["trajectory"]}
        self.unassigned = [n for n in nodes if n.key not in in_chain]

    # ------------------------------------------------------------------ evidence quality
    def _truncated(self, node) -> bool:
        x0, y0, x1, y1 = self.observation_of[node.key]["bbox"]
        h, w = self.image_size_of[node.camera]
        m = self.config.border_margin_px
        return x0 <= m or y0 <= m or x1 >= w - 1 - m or y1 >= h - 1 - m

    def _reliable(self, node) -> bool:
        c = self.config
        return bool(node.plausible and node.cluster_points >= c.reliable_min_points and self.observation_of[node.key]["orientation_axis_ratio"] <= c.reliable_max_axis_ratio
                    and node.cluster_depth <= c.reliable_max_depth_m and not self._truncated(node))

    # ------------------------------------------------------------------ 1+2: fusion per frame
    def fuse_frame(self, frame: int, nodes: list, stable_length: float | None, yaw_hint: float | None) -> ActorState:
        anchors = [n for n in nodes if self.roles[n.key].role == IDENTITY_ANCHOR]
        support = [n for n in nodes if self.roles[n.key].role == ASSOCIATION_SUPPORT]
        pool = anchors if anchors else support
        reliable = [n for n in pool if self._reliable(n)]
        selected = reliable if reliable else pool
        pts = np.concatenate([self.points[n.key] for n in selected if n.key in self.points]) if selected else np.zeros((0, 3))
        if len(pts) == 0:
            pts = np.array([n.center_world0 for n in selected])
        lo, hi = np.percentile(pts, [5, 95], axis=0)
        center = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, float(np.median(pts[:, 2]))]
        # observed extent along the vehicle axis (hint or principal axis of the points)
        if yaw_hint is None:
            xy = pts[:, :2] - pts[:, :2].mean(axis=0)
            if len(xy) >= 3:
                _, vecs = np.linalg.eigh(xy.T @ xy)
                axis = vecs[:, -1]
            else:
                axis = np.array([1.0, 0.0])
        else:
            axis = np.array([math.cos(yaw_hint), math.sin(yaw_hint)])
        along = pts[:, :2] @ axis
        extent = float(np.percentile(along, 95) - np.percentile(along, 5)) if len(along) else 0.0
        if stable_length is not None:
            sigma = max(0.3, (stable_length - min(extent, stable_length)) / 2)
        else:
            sigma = max(0.3, 2.0 - extent / 2)
        provenance = FUSED if len(selected) > 1 else (MEASURED_ANCHOR if anchors else MEASURED_SUPPORT)
        quality = "reliable" if reliable else ("anchor" if anchors else "support")
        return ActorState(frame=int(frame), center=[float(v) for v in center], yaw=float("nan"), provenance=provenance,
                          n_nodes=len(nodes), n_anchor=len(anchors), n_support=len(support), n_reliable=len(reliable),
                          cameras=sorted({n.camera for n in selected}), n_points=int(len(pts)), footprint_extent_m=extent,
                          position_sigma_m=float(sigma), quality=quality)

    # ------------------------------------------------------------------ 5: stable geometry
    def stable_geometry(self, nodes: list) -> dict:
        c = self.config
        reliable = [n for n in nodes if self._reliable(n)]
        if reliable:
            sizes = np.array([n.size for n in reliable])
            length = float(np.percentile(sizes[:, 0], c.length_percentile)); width = float(np.median(sizes[:, 1])); height = float(np.median(sizes[:, 2]))
            iqr = np.percentile(sizes, 75, axis=0) - np.percentile(sizes, 25, axis=0)
            if len(reliable) >= 5 and iqr[0] <= 0.6:
                confidence = "high"
            elif len(reliable) >= 3:
                confidence = "medium"
            else:
                confidence = "low"
            source = "reliable_boxes"
        else:
            plaus = [n for n in nodes if n.plausible and self.roles[n.key].role == IDENTITY_ANCHOR and not self._truncated(n)]
            if plaus:
                sizes = np.array([n.size for n in plaus]); length, width, height = (float(np.percentile(sizes[:, 0], c.length_percentile)), float(np.median(sizes[:, 1])), float(np.median(sizes[:, 2])))
                iqr = np.percentile(sizes, 75, axis=0) - np.percentile(sizes, 25, axis=0); confidence = "low"; source = "plausible_anchors_fallback"
            else:
                length, width, height = c.car_prior_lwh; iqr = np.zeros(3); confidence = "prior"; source = "car_prior"; sizes = np.zeros((0, 3))
        clamped = False
        if True:  # passenger-car bounds are a class prior, applied to every estimate and always flagged
            (l0, l1), (w0, w1), (h0, h1) = c.low_confidence_clamp_lwh
            new = (min(max(length, l0), l1), min(max(width, w0), w1), min(max(height, h0), h1))
            clamped = new != (length, width, height); length, width, height = new
        return {"length": round(length, 3), "width": round(width, 3), "height": round(height, 3), "n_reliable": len(reliable), "n_used": int(len(sizes)),
                "spread_iqr_lwh": [round(float(v), 3) for v in iqr], "confidence": confidence, "source": source, "clamped_to_car_bounds": clamped}

    # ------------------------------------------------------------------ 3: motion classification
    def classify_motion(self, states: list[ActorState], reference_length: float) -> dict:
        c = self.config
        frames = np.array([s.frame for s in states]); pos = np.array([s.center[:2] for s in states])
        anchor_mask = np.array([s.n_anchor > 0 for s in states])
        use_anchors = anchor_mask.sum() >= c.min_evidence_frames
        if use_anchors:
            frames, pos = frames[anchor_mask], pos[anchor_mask]
        smooth = np.array([np.median(pos[np.abs(frames - f) <= c.smoothing_half_window], axis=0) for f in frames])
        k = max(1, min(3, len(frames) // 4))
        start, end = np.median(smooth[:k], axis=0), np.median(smooth[-k:], axis=0)
        displacement = float(np.linalg.norm(end - start))
        # per-interval velocity on the smoothed track
        vel = np.diff(smooth, axis=0) / (np.diff(frames)[:, None] * FRAME_DT) if len(frames) > 1 else np.zeros((0, 2))
        speed = np.linalg.norm(vel, axis=1)
        heading = np.arctan2(vel[:, 1], vel[:, 0]) if len(vel) else np.zeros(0)
        # sustained consistent motion: consecutive intervals with speed >= moving and heading change <= tolerance
        best_seg = 0.0; run_start = None
        for i in range(len(speed)):
            ok = speed[i] >= c.moving_speed_m_s and (i == 0 or run_start is None or abs(_wrap(heading[i] - heading[i - 1])) <= math.radians(c.heading_consistency_deg))
            if ok:
                if run_start is None:
                    run_start = i
                if i - run_start + 1 >= c.min_moving_intervals:
                    best_seg = max(best_seg, float(np.linalg.norm(smooth[i + 1] - smooth[run_start])))
            else:
                run_start = i if speed[i] >= c.moving_speed_m_s else None
        insufficient = len(frames) < c.min_evidence_frames
        by_displacement = displacement > c.displacement_factor * reference_length
        by_segment = best_seg > c.segment_displacement_factor * reference_length
        # short chains: consistent sustained motion alone could still be progressive un-occlusion, so only the displacement bound counts
        dynamic = by_displacement or (by_segment and not insufficient)
        # stationary / moving segmentation of the whole observed span (frame-level, smoothed)
        per_frame_speed = np.zeros(len(frames))
        if len(speed):
            per_frame_speed[1:] = speed; per_frame_speed[0] = speed[0]
        stationary = per_frame_speed < c.stationary_speed_m_s
        segments = []
        i = 0
        while i < len(frames):
            j = i
            while j + 1 < len(frames) and stationary[j + 1] == stationary[i]:
                j += 1
            segments.append({"kind": "stationary" if stationary[i] else "moving", "frames": [int(frames[i]), int(frames[j])], "n": int(j - i + 1)})
            i = j + 1
        long_stops = [s for s in segments if s["kind"] == "stationary" and s["n"] >= c.min_stationary_frames]
        if not dynamic:
            sub = "permanently_stationary"
        else:
            first_stop = long_stops and long_stops[0]["frames"][0] == int(frames[0])
            last_stop = long_stops and long_stops[-1]["frames"][1] == int(frames[-1])
            sub = "queued_then_moving" if first_stop else ("moving_then_stopped" if last_stop else "moving")
            if first_stop and last_stop:
                sub = "queued_then_moving_then_stopped"
        return {"state": "dynamic" if dynamic else "static", "subcategory": sub, "net_displacement_m": round(displacement, 2),
                "reference_length_m": round(reference_length, 2), "drift_bound_m": round(c.displacement_factor * reference_length, 2),
                "best_sustained_segment_m": round(best_seg, 2), "max_smoothed_speed_m_s": round(float(speed.max()) if len(speed) else 0.0, 2),
                "segments": segments, "n_states_used": int(len(frames)), "basis": "anchors" if use_anchors else "all_measured",
                "evidence": "insufficient" if insufficient else "sufficient", "dynamic_by": [k for k, v in (("displacement", by_displacement), ("sustained_segment", by_segment and not insufficient)) if v]}

    # ------------------------------------------------------------------ 4: trajectory completion
    def complete_trajectory(self, measured: dict[int, ActorState], motion: dict, chain_frames_all: range) -> tuple[list[ActorState], dict]:
        c = self.config
        frames = sorted(measured)
        out: dict[int, ActorState] = dict(measured)
        counts = {INTERPOLATED: 0, STATIONARY_HOLD: 0, BACKFILLED: 0, "unfilled_gap_frames": 0}
        stationary_frames = {f for seg in motion["segments"] if seg["kind"] == "stationary" for f in range(seg["frames"][0], seg["frames"][1] + 1)}
        # internal gaps
        for a, b in zip(frames[:-1], frames[1:]):
            if b - a <= 1:
                continue
            gap = b - a - 1
            sa, sb = measured[a], measured[b]
            dist = float(np.linalg.norm(np.array(sa.center[:2]) - np.array(sb.center[:2])))
            hold = dist <= c.stationary_hold_distance_m and (a in stationary_frames or b in stationary_frames)
            if gap > c.max_interpolation_gap and not hold:
                filled = self._backfill(out, range(a + 1, b), sa, sb)
                counts[BACKFILLED] += filled; counts["unfilled_gap_frames"] += gap - filled
                continue
            for f in range(a + 1, b):
                t = (f - a) / (b - a)
                if hold:
                    center = [(x + y) / 2 for x, y in zip(sa.center, sb.center)]; prov = STATIONARY_HOLD; counts[STATIONARY_HOLD] += 1
                else:
                    center = [x + t * (y - x) for x, y in zip(sa.center, sb.center)]; prov = INTERPOLATED; counts[INTERPOLATED] += 1
                out[f] = ActorState(frame=f, center=center, yaw=float("nan"), provenance=prov, position_sigma_m=max(sa.position_sigma_m, sb.position_sigma_m) + 0.1 * min(f - a, b - f))
        # bounded extension by consistent unassigned evidence only (no free extrapolation)
        lo, hi = frames[0], frames[-1]
        ext_before = self._backfill(out, range(max(chain_frames_all.start, lo - c.backfill_max_extension), lo), measured[lo], None)
        ext_after = self._backfill(out, range(hi + 1, min(chain_frames_all.stop, hi + 1 + c.backfill_max_extension)), None, measured[hi])
        counts[BACKFILLED] += ext_before + ext_after
        return [out[f] for f in sorted(out)], counts

    def _backfill(self, out: dict[int, ActorState], frames: range, before: ActorState | None, after: ActorState | None) -> int:
        """Attach unassigned observations that lie within the backfill radius of the local constant-velocity prediction."""
        c = self.config
        filled = 0
        anchor = before if before is not None else after
        other = after if before is not None else None
        # local velocity from the two bounding states when available, else from the nearest measured neighbours
        if before is not None and after is not None and after.frame != before.frame:
            vel = (np.array(after.center) - np.array(before.center)) / ((after.frame - before.frame) * FRAME_DT)
        else:
            vel = self._local_velocity(out, anchor.frame)
        for f in (frames if before is not None else reversed(frames)):
            pred = np.array(anchor.center) + vel * ((f - anchor.frame) * FRAME_DT)
            cands = [n for n in self.unassigned if n.frame == f and np.linalg.norm(np.array(n.center_world0[:2]) - pred[:2]) <= c.backfill_radius_m]
            if not cands:
                if other is None:
                    break   # extension stops at the first frame without evidence
                continue
            best = max(cands, key=lambda n: (self.roles[n.key].role == ASSOCIATION_SUPPORT, n.cluster_points))
            out[f] = ActorState(frame=f, center=[float(v) for v in best.center_world0], yaw=float("nan"), provenance=BACKFILLED, n_nodes=1,
                                n_support=int(self.roles[best.key].role == ASSOCIATION_SUPPORT), cameras=[best.camera], n_points=int(best.cluster_points),
                                position_sigma_m=1.0, quality="backfilled_" + self.roles[best.key].role.lower())
            filled += 1
            anchor = out[f]
        return filled

    def _local_velocity(self, out: dict[int, ActorState], frame: int) -> np.ndarray:
        frames = sorted(f for f in out if out[f].provenance in (MEASURED_ANCHOR, MEASURED_SUPPORT, FUSED) and abs(f - frame) <= 5)
        if len(frames) < 2:
            return np.zeros(3)
        t = np.array(frames) * FRAME_DT; p = np.array([out[f].center for f in frames])
        return np.array([np.polyfit(t, p[:, k], 1)[0] for k in range(3)])

    # ------------------------------------------------------------------ 6: orientation
    def assign_yaw(self, states: list[ActorState], nodes_by_frame: dict[int, list], motion: dict, ego_heading_of: dict[int, float]) -> None:
        c = self.config
        frames = [s.frame for s in states]; pos = np.array([s.center[:2] for s in states])
        # motion heading per frame (central differences on the completed trajectory) where moving
        motion_heading: dict[int, float] = {}
        if motion["state"] == "dynamic":
            for i, s in enumerate(states):
                a, b = max(0, i - 3), min(len(states) - 1, i + 3)
                if b > a:
                    d = pos[b] - pos[a]; v = d / ((frames[b] - frames[a]) * FRAME_DT)
                    if np.linalg.norm(v) >= c.moving_speed_m_s and np.linalg.norm(d) >= 1.0:
                        motion_heading[s.frame] = float(math.atan2(d[1], d[0]))
        # box yaw candidates from reliable nodes (axis, ambiguous by pi)
        box_axis: dict[int, float] = {}
        for f, nodes in nodes_by_frame.items():
            rel = [n for n in nodes if self._reliable(n)]
            if rel:
                box_axis[f] = _circ_median(np.array([n.yaw_world0 for n in rel]) % math.pi)
        # global reference heading: motion (if the chain ever moves) else ego heading at the first frame
        if motion_heading:
            reference = _circ_median(np.array(list(motion_heading.values())))
            reference_source = "motion"
        else:
            reference = ego_heading_of.get(frames[0], 0.0)
            reference_source = "ego_heading"
        if motion["state"] == "static":
            # a permanently stationary vehicle has one orientation: circular median of the reliable box axes (mod pi),
            # sign resolved once against the ego heading (parked vehicles align with the road), held for every frame
            if box_axis:
                axis = _circ_median(np.array(list(box_axis.values())) % math.pi); yaw = _closest_axis(axis, reference); src = "reliable_box_constant"
            else:
                yaw = reference; src = f"reference_{reference_source}"
            for s in states:
                s.yaw = float(_wrap(yaw)); s.yaw_source = src
            return
        previous: float | None = None
        for s in states:
            if s.frame in box_axis:
                yaw = _closest_axis(box_axis[s.frame], motion_heading.get(s.frame, previous if previous is not None else reference)); src = "reliable_box"
            elif s.frame in motion_heading:
                yaw = motion_heading[s.frame]; src = "motion_direction"
            elif previous is not None:
                yaw = previous; src = "temporal_hold"
            else:
                yaw = reference; src = f"reference_{reference_source}"
            if previous is not None and abs(_wrap(yaw - previous)) > math.pi / 2:
                yaw = _closest_axis(yaw, previous); src += "+flip_corrected"
            s.yaw = float(_wrap(yaw)); s.yaw_source = src; previous = s.yaw
        # light circular-median smoothing over +-2 frames (flips are impossible after the continuity pass above)
        raw_yaw = [s.yaw for s in states]
        for i, s in enumerate(states):
            s.yaw = _circ_median(np.array(raw_yaw[max(0, i - 2): i + 3]))

    # ------------------------------------------------------------------ orchestration
    def build(self, ego_heading_of: dict[int, float], all_frames: range) -> list[dict]:
        actors = []
        for chain in self.chains:
            nodes = [self.node_of[(n["frame"], n["camera"], n["seamseg_id"])] for n in chain["trajectory"]]
            by_frame: dict[int, list] = {}
            for n in nodes:
                by_frame.setdefault(n.frame, []).append(n)
            geometry = self.stable_geometry(nodes)
            ref_len = float(np.clip(geometry["length"], 3.5, 7.0)) if geometry["source"] != "car_prior" else self.config.car_prior_lwh[0]
            measured = {f: self.fuse_frame(f, ns, geometry["length"] if geometry["source"] != "car_prior" else None, None) for f, ns in sorted(by_frame.items())}
            motion = self.classify_motion(list(measured.values()), ref_len)
            if motion["state"] == "dynamic":
                states, counts = self.complete_trajectory(measured, motion, all_frames)
            else:
                states, counts = [measured[f] for f in sorted(measured)], {INTERPOLATED: 0, STATIONARY_HOLD: 0, BACKFILLED: 0, "unfilled_gap_frames": 0}
            self.assign_yaw(states, by_frame, motion, ego_heading_of)
            prov = {}
            for s in states:
                prov[s.provenance] = prov.get(s.provenance, 0) + 1
            actors.append({
                "duplicate_of": None,
                "actor_candidate_id": f"chain{chain['chain_id']}", "chain_id": chain["chain_id"], "v2_tracks": chain["track_ids"], "v2_cameras": chain["cameras"],
                "historical_candidates": chain["candidates"], "historical_actors": chain["actors"], "n_nodes": chain["n_nodes"],
                "measured_frames": len(measured), "pose_frames": len(states), "frame_range": [states[0].frame, states[-1].frame] if states else None,
                "provenance_counts": prov, "completion": counts, "motion": motion, "geometry": geometry,
                "fusion_quality": {"reliable_frames": sum(s.quality == "reliable" for s in measured.values()), "anchor_frames": sum(s.n_anchor > 0 for s in measured.values()),
                                   "support_only_frames": sum(s.n_anchor == 0 for s in measured.values()), "multi_node_frames": sum(s.n_nodes > 1 for s in measured.values()),
                                   "median_position_sigma_m": round(float(np.median([s.position_sigma_m for s in measured.values()])), 2)},
                "yaw_sources": {k: sum(1 for s in states if s.yaw_source.startswith(k)) for k in ("reliable_box", "motion_direction", "temporal_hold", "reference")},
                "max_yaw_step_deg": round(float(np.degrees(max((abs(_wrap(b.yaw - a.yaw)) for a, b in zip(states[:-1], states[1:])), default=0.0))), 1),
                "states": [asdict(s) for s in states],
            })
        self._mark_duplicates(actors)
        return actors

    def _mark_duplicates(self, actors: list[dict]) -> None:
        """A smaller chain whose states stay within ``duplicate_distance_m`` of a larger chain (same frames) is a fragment of it."""
        c = self.config
        order = sorted(actors, key=lambda a: -a["measured_frames"])
        for i, small in enumerate(order):
            if small["motion"]["state"] != "dynamic":
                continue
            small_states = {s["frame"]: np.array(s["center"][:2]) for s in small["states"] if s["provenance"] in (MEASURED_ANCHOR, MEASURED_SUPPORT, FUSED)}
            for big in order[:i]:
                if big["duplicate_of"] is not None or big["measured_frames"] <= small["measured_frames"]:
                    continue
                big_states = {s["frame"]: np.array(s["center"][:2]) for s in big["states"]}
                shared = [f for f in small_states if f in big_states]
                if len(shared) < max(1, int(math.ceil(c.duplicate_min_fraction * len(small_states)))):
                    continue
                close = sum(np.linalg.norm(small_states[f] - big_states[f]) <= c.duplicate_distance_m for f in shared)
                if close >= c.duplicate_min_fraction * len(small_states):
                    small["duplicate_of"] = big["actor_candidate_id"]
                    break

    def refine_geometry_with_semantic_footprint(self, actor: dict, semantic_points_by_frame: dict[int, np.ndarray]) -> None:
        """Optional: extents of six-camera removal-evidence points around the fused centre (world0), per frame -> robust maximum.

        Uses only removal evidence already attributed to a vehicle surface; never creates identity.  Reported next to the
        PCA-box geometry; when it is larger it becomes the mask geometry (partial views only under-estimate a rigid body).
        """
        c = self.config
        extents = []; recentred = 0; contaminated = 0
        (l0, l1), (w0, w1), (h0, h1) = c.low_confidence_clamp_lwh
        for s in actor["states"]:
            pts = semantic_points_by_frame.get(s["frame"])
            if pts is None or not len(pts):
                continue
            centre = np.array(s["center"][:2]); axis = np.array([math.cos(s["yaw"]), math.sin(s["yaw"])]); perp = np.array([-axis[1], axis[0]])
            rel = pts[:, :2] - centre; along_all = rel @ axis; across_all = rel @ perp
            # oriented gate: one vehicle length along the heading, one lane across (a circle around the biased fused centre cuts the far end)
            gate = (np.abs(along_all) <= l1) & (np.abs(across_all) <= w1 * 0.75) & (pts[:, 2] - s["center"][2] > -1.5) & (pts[:, 2] - s["center"][2] < 2.0)
            near = pts[gate]
            if len(near) < c.semantic_footprint_min_points:
                continue
            along = along_all[gate]; across = across_all[gate]
            a_lo, a_hi = np.percentile(along, [3, 97]); x_lo, x_hi = np.percentile(across, [3, 97])
            # a footprint larger than a passenger car (+ margin) means a neighbouring vehicle entered the gate: skip the frame
            if (a_hi - a_lo) > l1 + 0.5 or (x_hi - x_lo) > w1 + 0.3:
                contaminated += 1
                continue
            extents.append((a_hi - a_lo, x_hi - x_lo, np.percentile(near[:, 2], 98) - np.percentile(near[:, 2], 2), len(near)))
            # re-centre the fused state on the footprint midpoint (partial SeamSeg clusters sit on the visible face)
            shift = axis * (a_hi + a_lo) / 2 + perp * (x_hi + x_lo) / 2
            if np.linalg.norm(shift) > 0.05:
                s.setdefault("center_before_recentre", list(s["center"])); s["center"] = [float(s["center"][0] + shift[0]), float(s["center"][1] + shift[1]), s["center"][2]]
                s["provenance"] = s["provenance"] if s["provenance"].endswith("+recentred") else s["provenance"] + "+recentred"; recentred += 1
        g = actor["geometry"]; g["recentred_states"] = recentred; g["semantic_footprint_contaminated_frames"] = contaminated
        if len(extents) < 3:
            g["semantic_footprint"] = {"frames": len(extents), "used": False}
            return
        e = np.array(extents)
        L, W, H = float(np.percentile(e[:, 0], 90)), float(np.percentile(e[:, 1], 90)), float(np.percentile(e[:, 2], 90))
        Lc, Wc, Hc = min(max(L, l0), l1), min(max(W, w0), w1), min(max(H, h0), h1)
        g["semantic_footprint"] = {"frames": int(len(e)), "length": round(L, 3), "width": round(W, 3), "height": round(H, 3), "median_points": int(np.median(e[:, 3])), "used": False}
        if Lc > g["length"] or Wc > g["width"]:
            g["pca_box_geometry"] = {"length": g["length"], "width": g["width"], "height": g["height"]}
            g["length"], g["width"], g["height"] = round(max(Lc, g["length"]), 3), round(max(Wc, g["width"]), 3), round(max(Hc, g["height"]), 3)
            g["source"] = g["source"] + "+semantic_footprint"; g["semantic_footprint"]["used"] = True


# ---------------------------------------------------------------------- 7: six-camera masks (diagnostics)
def box_corners(center, yaw: float, lwh) -> np.ndarray:
    L, W, H = lwh
    local = np.array([[sx * L / 2, sy * W / 2, sz * H / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return (rotation_z(yaw) @ local.T).T + np.asarray(center)


def project_hull(corners_h: np.ndarray, entry: dict) -> np.ndarray | None:
    """Convex hull of the projected 3D box in a converted camera entry (bool HxW) or None when behind/outside."""
    w2c = np.linalg.inv(np.asarray(entry["camtoworld"], float)); K = np.asarray(entry["intrinsics"], float)
    cam = (w2c[:3, :3] @ corners_h.T).T + w2c[:3, 3]
    cam = cam[cam[:, 2] > 0.1]
    if len(cam) < 3:
        return None
    proj = (K[:3, :3] @ cam.T).T; uv = proj[:, :2] / proj[:, 2:3]
    H, W = int(entry["height"]), int(entry["width"])
    if uv[:, 0].max() < 0 or uv[:, 0].min() >= W or uv[:, 1].max() < 0 or uv[:, 1].min() >= H:
        return None
    hull = cv2.convexHull(np.round(np.clip(uv, -1e4, 1e4)).astype(np.int32))
    mask = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(mask, hull, 1)
    return mask.astype(bool)


def refine_with_semantics(hull: np.ndarray, semantic: np.ndarray, config: HandoffConfig) -> tuple[np.ndarray, str]:
    vehicle = np.isin(semantic, VEHICLE_CLASSES).astype(np.uint8)
    if config.semantic_dilate_px > 0:
        vehicle = cv2.dilate(vehicle, np.ones((2 * config.semantic_dilate_px + 1,) * 2, np.uint8))
    refined = hull & vehicle.astype(bool)
    if hull.sum() == 0:
        return hull, "empty"
    if refined.sum() < config.semantic_min_fraction * hull.sum():
        return hull, "hull_only_semantic_miss"
    return refined, "hull_and_semantics"
