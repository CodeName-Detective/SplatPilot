"""Improved extraction options: box completion of single-face clusters, world-frame constant-velocity tracking, config overrides.

Synthetic geometry only (no raw scene); the Scene 1 regression (test_actor_extraction_scene1.py) proves the legacy defaults
are untouched.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.completion import (
    complete_observation, complete_track, heading_directions, plausible_for_class,
)
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.config import (
    ActorExtractionConfig, Box3DConfig, CompletionConfig, Tracking3DConfig, class_name,
)
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.motion_filter import (
    ScanIndex, apply_motion_filter, observation_static_scores, static_overlap,
)
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.config import MotionFilterConfig
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.tracking_3d import track_world_cv


def _face_points(center_xy, heading, width=1.8, depth=0.3, height=1.2, n=400, seed=0):
    """LiDAR-like points on one vertical face (vehicle width across the heading, ``depth`` thick along it)."""
    rng = np.random.default_rng(seed)
    h = np.array([math.cos(heading), math.sin(heading)]); p = np.array([-h[1], h[0]])
    along = rng.uniform(-depth / 2, depth / 2, n); across = rng.uniform(-width / 2, width / 2, n)
    xy = np.asarray(center_xy) + np.outer(along, h) + np.outer(across, p)
    z = rng.uniform(-0.6, -0.6 + height, n)
    return np.column_stack([xy, z])


def _record(frame, center_base, size, yaw=0.0, plausible=False, camera="camera_ring_front", sid=0, pts=100):
    return {"frame": frame, "camera": camera, "seamseg_id": sid, "class": 58, "center_base": list(center_base), "center_world0": list(center_base),
            "size": list(size), "yaw_base": yaw, "yaw_world0": yaw, "plausible": plausible, "cluster_points": pts, "cluster_depth_median": 10.0}


def test_default_config_is_legacy():
    cfg = ActorExtractionConfig()
    assert not cfg.completion.enabled and cfg.tracking3d.mode == "legacy" and cfg.vehicle_classes == (58,) and not cfg.allow_missing_images
    assert cfg.to_dict()["version"] == "1.5.0"


def test_from_overrides_nested_and_unknown():
    cfg = ActorExtractionConfig.from_overrides({"completion": {"enabled": True}, "tracking3d": {"mode": "world_cv", "max_gap": 7}, "vehicle_classes": [57, 58]})
    assert cfg.completion.enabled and cfg.tracking3d.mode == "world_cv" and cfg.tracking3d.max_gap == 7 and cfg.vehicle_classes == (57, 58)
    assert cfg.tracking3d.gate_base_m == Tracking3DConfig().gate_base_m   # untouched fields keep defaults
    with pytest.raises(KeyError):
        ActorExtractionConfig.from_overrides({"tracking3d": {"nope": 1}})


def test_class_names_and_class_plausibility():
    assert class_name(58) == "car" and class_name(63) == "truck" and class_name(999) == "car"
    box, comp = Box3DConfig(), CompletionConfig()
    assert plausible_for_class([4.0, 1.8, 1.4], "car", box, comp) and not plausible_for_class([9.0, 2.5, 3.0], "car", box, comp)
    assert plausible_for_class([9.0, 2.5, 3.0], "bus", box, comp) and not plausible_for_class([1.0, 0.5, 0.5], "bus", box, comp)


def test_heading_from_motion_local_then_net_then_none():
    cfg = CompletionConfig()
    frames = np.arange(10)
    moving = np.column_stack([np.linspace(0, 9, 10), np.zeros(10), np.zeros(10)])
    dirs = heading_directions(moving, frames, cfg)
    assert all(d is not None and abs(d[0] - 1.0) < 1e-9 for d in dirs)
    slow = np.column_stack([np.linspace(0, 2.5, 10), np.zeros(10), np.zeros(10)])   # 0.28 m/frame < local step, net 2.5 m >= 2 m
    dirs = heading_directions(slow, frames, cfg)
    assert all(d is not None and abs(d[0] - 1.0) < 1e-9 for d in dirs)
    still = np.zeros((10, 3))
    assert all(d is None for d in heading_directions(still, frames, cfg))


def test_completion_extends_rear_face_away_from_ego():
    """A car 10 m ahead seen from behind: the visible face is its rear; the completed centre lies half a length further."""
    cfg = CompletionConfig(); T = np.eye(4)
    pts = _face_points((10.0, 0.0), heading=0.0)
    rec = _record(0, (10.0, 0.0, 0.0), (1.8, 0.3, 1.2), plausible=False)
    ok = complete_observation(rec, pts, np.array([1.0, 0.0, 0.0]), (3.4, 1.5, 1.3), T_world0_from_frame=T, config=cfg, heading_source="motion", target_source="class_target")
    assert ok and rec["completed"] and rec["plausible"]
    cx, cy, _ = rec["center_base"]
    assert abs(cx - (10.0 - 0.15 + 3.4 / 2)) < 0.1 and abs(cy) < 0.1          # near edge at 9.85 m, +L/2 away from the ego
    assert rec["size"][0] == pytest.approx(3.4) and rec["size"][1] >= 1.5 and rec["completion"]["shift_along_m"] > 1.0
    assert rec["yaw_base"] == pytest.approx(0.0, abs=1e-6)


def test_completion_behind_ego_extends_backwards():
    cfg = CompletionConfig(); T = np.eye(4)
    pts = _face_points((-10.0, 0.0), heading=0.0)
    rec = _record(0, (-10.0, 0.0, 0.0), (1.8, 0.3, 1.2))
    assert complete_observation(rec, pts, np.array([1.0, 0.0, 0.0]), (3.4, 1.5, 1.3), T_world0_from_frame=T, config=cfg, heading_source="motion", target_source="class_target")
    assert rec["center_base"][0] < -10.0 - 1.0   # extends further behind


def test_completion_pca_fallback_end_face_turns_heading():
    """Without motion, an end face (visible length ≈ car width) means the heading is perpendicular to the PCA axis."""
    cfg = CompletionConfig(); T = np.eye(4)
    pts = _face_points((10.0, 0.0), heading=0.0)          # face spans y (PCA axis = y), vehicle heading = x
    rec = _record(0, (10.0, 0.0, 0.0), (1.8, 0.3, 1.2), yaw=math.pi / 2)
    assert complete_observation(rec, pts, None, (3.4, 1.5, 1.3), T_world0_from_frame=T, config=cfg, heading_source="pca", target_source="class_target")
    assert rec["heading_source"] == "pca_end_face" and abs(rec["yaw_base"]) < 1e-6 and rec["center_base"][0] > 11.0
    mid = _record(0, (10.0, 0.0, 0.0), (3.0, 0.3, 1.2), yaw=0.0)
    assert not complete_observation(mid, _face_points((10.0, 0.0), heading=math.pi / 2, width=3.0), None, (3.4, 1.5, 1.3), T_world0_from_frame=T, config=cfg, heading_source="pca", target_source="class_target")


def test_complete_track_uses_track_median_and_keeps_plausible():
    cfg = CompletionConfig(); T = np.eye(4)
    obs = [_record(f, (10.0 + f, 0.0, 0.0), (1.8, 0.3, 1.2), sid=f) for f in range(6)]
    obs[0].update({"plausible": True, "size": [3.6, 1.6, 1.4]}); obs[1].update({"plausible": True, "size": [3.8, 1.7, 1.4]})
    clusters = {f: _face_points((10.0 + f, 0.0), heading=0.0, seed=f) for f in range(6)}
    counts = complete_track(obs, lambda o: clusters[o["frame"]], lambda f: T, cfg, Box3DConfig())
    assert counts == {"completed": 4, "skipped": 0}
    assert "completed" not in obs[0] and obs[0]["size"] == [3.6, 1.6, 1.4]
    assert obs[2]["completion"]["target_source"] == "track_median" and obs[2]["size"][0] == pytest.approx(3.7)
    assert obs[2]["measured_size"][0] == pytest.approx(1.8)


def test_world_cv_tracker_follows_one_vehicle_and_separates_a_jump():
    cfg = Tracking3DConfig()
    obs = [_record(f, (f * 1.0, 0.0, 0.0), (3.4, 1.5, 1.3), plausible=True, sid=f) for f in range(20)]
    obs += [_record(f, (-30.0 + f * 1.0, 20.0, 0.0), (3.4, 1.5, 1.3), plausible=True, sid=100 + f) for f in range(5, 15)]
    segs = track_world_cv(obs, lambda o: 0 if o["seamseg_id"] < 100 else 1, cfg)
    assert len(segs) == 2 and sorted(s["n_obs"] for s in segs) == [10, 20]
    long = max(segs, key=lambda s: s["n_obs"])
    assert long["displacement_m"] == pytest.approx(19.0) and long["first_frame"] == 0 and long["last_frame"] == 19 and "secondary_observations" not in long


def test_world_cv_tracker_bridges_gaps_and_merges_second_camera():
    cfg = Tracking3DConfig()
    obs = [_record(f, (f * 1.0, 0.0, 0.0), (3.4, 1.5, 1.3), plausible=True, sid=f) for f in range(20) if f not in (7, 8, 9)]
    obs += [_record(f, (f * 1.0 + 0.3, 0.1, 0.0), (3.4, 1.5, 1.3), plausible=True, camera="camera_ring_rear", sid=50 + f, pts=50) for f in range(10, 14)]
    segs = track_world_cv(obs, lambda o: 0, cfg)
    assert len(segs) == 1
    seg = segs[0]
    assert seg["n_obs"] == 17 and seg["camera"] == "camera_ring_front+camera_ring_rear"
    assert len(seg["secondary_observations"]) == 4 and all(o["camera"] == "camera_ring_rear" for o in seg["secondary_observations"])


def test_world_cv_tracker_prefers_larger_cluster_as_primary():
    cfg = Tracking3DConfig()
    obs = [_record(f, (f * 1.0, 0.0, 0.0), (3.4, 1.5, 1.3), plausible=True, sid=f, pts=10) for f in range(5)]
    obs += [_record(f, (f * 1.0, 0.2, 0.0), (3.4, 1.5, 1.3), plausible=True, camera="camera_ring_rear", sid=50 + f, pts=500) for f in range(5)]
    segs = track_world_cv(obs, lambda o: 0, cfg)
    assert len(segs) == 1 and all(o["camera"] == "camera_ring_rear" for o in segs[0]["observations"])


def test_world_cv_tracker_does_not_chain_parked_cars():
    """Parked cars 6 m apart, each visible for a few frames in turn (ego driving past): never merged into a moving actor."""
    cfg = Tracking3DConfig()
    obs = []
    for k in range(5):
        for f in range(k * 6, k * 6 + 4):     # car k visible frames 6k..6k+3, then a 2-frame gap before car k+1 appears
            obs.append(_record(f, (k * 6.0, 0.0, 0.0), (3.4, 1.5, 1.3), plausible=True, sid=100 * k + f))
    segs = track_world_cv(obs, lambda o: o["seamseg_id"] // 100, cfg)
    assert len(segs) == 5 and all(s["displacement_m"] < 0.01 for s in segs)


def test_world_cv_tracker_safety_split_at_large_step():
    cfg = Tracking3DConfig(gate_base_m=50.0)   # absurd gate: force the association, then rely on the safety split
    obs = [_record(f, (f * 1.0, 0.0, 0.0), (3.4, 1.5, 1.3), plausible=True, sid=f) for f in range(5)]
    obs += [_record(f, (40.0 + f * 1.0, 0.0, 0.0), (3.4, 1.5, 1.3), plausible=True, sid=f) for f in range(5, 10)]
    segs = track_world_cv(obs, lambda o: 0, cfg)
    assert len(segs) == 2 and all(s["source_3d_track"] == 0 for s in segs) and sorted(s["n_obs"] for s in segs) == [5, 5]


def test_motion_filter_demotes_parked_but_keeps_moving():
    """Scans: a parked car's points are present in every scan; a moving car's points shift 1 m/frame. Observations are the
    clusters themselves; the parked candidate is demoted, the moving one keeps training_ready."""
    cfg = MotionFilterConfig(enabled=True)
    rng = np.random.default_rng(1)
    parked = np.column_stack([rng.uniform(20, 23.4, 300), rng.uniform(5, 5.2, 300), rng.uniform(0, 1.2, 300)])
    car0 = np.column_stack([rng.uniform(0, 3.4, 300), rng.uniform(-5, -4.8, 300), rng.uniform(0, 1.2, 300)])
    def scan(frame):
        return np.vstack([parked, car0 + np.array([1.0 * frame, 0.0, 0.0])])
    obs = []; clusters = {}
    for f in range(20):
        for sid, pts in ((0, parked), (1, car0 + np.array([1.0 * f, 0.0, 0.0]))):
            o = _record(f, pts.mean(axis=0), (3.4, 1.5, 1.3), plausible=True, sid=sid); obs.append(o); clusters[(f, o["camera"], sid)] = pts
    scores = observation_static_scores(lambda o: clusters[(o["frame"], o["camera"], o["seamseg_id"])], obs, ScanIndex(scan), cfg)
    assert all(scores[(f, "camera_ring_front", 0)] > 0.95 for f in range(20))
    assert all(scores[(f, "camera_ring_front", 1)] < 0.3 for f in range(5, 15))
    cands = [{"observations": [o for o in obs if o["seamseg_id"] == 0], "training_ready": True, "training_rejection_reason": None},
             {"observations": [o for o in obs if o["seamseg_id"] == 1], "training_ready": True, "training_rejection_reason": None}]
    stats = apply_motion_filter(cands, scores, cfg)
    assert stats == {"demoted": 1, "scored": 2}
    assert not cands[0]["training_ready"] and cands[0]["training_rejection_reason"] == "lidar_static" and cands[0]["lidar_static_fraction"] == 1.0
    assert cands[1]["training_ready"] and cands[1]["lidar_static_fraction"] < 0.3 and cands[1]["lidar_moving_observations"] >= 14
    # stop-and-go: 16 static frames then 4 moving ones keeps training (moving phase counts), 3 moving ones does not
    stop_go = {"observations": [o for o in obs if o["seamseg_id"] == 0][:16] + [o for o in obs if o["seamseg_id"] == 1][5:9], "training_ready": True, "training_rejection_reason": None}
    short = {"observations": [o for o in obs if o["seamseg_id"] == 0][:16] + [o for o in obs if o["seamseg_id"] == 1][5:8], "training_ready": True, "training_rejection_reason": None}
    apply_motion_filter([stop_go, short], scores, cfg)
    assert stop_go["training_ready"] and not short["training_ready"]


def test_static_overlap_without_scans_is_no_evidence():
    assert static_overlap(np.zeros((5, 3)), [], 0.3) == 1.0


def test_world_cv_tracker_follows_fast_traffic_from_the_first_observation():
    """A car at 3 m/frame (arterial speed) must be one track, not 20 single-observation tracks."""
    cfg = Tracking3DConfig()
    obs = [_record(f, (f * 3.0, 0.0, 0.0), (3.4, 1.5, 1.3), plausible=True, sid=f) for f in range(20)]
    segs = track_world_cv(obs, lambda o: 0, cfg)
    assert len(segs) == 1 and segs[0]["n_obs"] == 20
