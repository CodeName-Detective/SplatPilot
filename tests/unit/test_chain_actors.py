"""Offline physical-chain -> actor handoff (experimental): fusion preference, motion policy, yaw continuity, projection."""

from __future__ import annotations

import math

import numpy as np

from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.experimental import chain_actors as ca
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.experimental.physical_chains_v2 import ASSOCIATION_SUPPORT, IDENTITY_ANCHOR


class _Node:
    def __init__(self, key, center, points, role, size=(4.4, 1.8, 1.5), plausible=True, axis_ratio=0.2, depth=15.0, bbox=(500, 500, 900, 800), yaw=0.0):
        self.key = key; self.frame, self.camera, self.seamseg_id = key; self.center_world0 = np.array(center, float); self.cluster_points = points
        self.size = np.array(size, float); self.plausible = plausible; self.cluster_depth = depth; self.yaw_world0 = yaw; self.track_id = 0
        self._axis_ratio = axis_ratio; self._bbox = bbox


class _Role:
    def __init__(self, role): self.role = role


def _builder(nodes, roles, points):
    b = ca.ChainActorBuilder.__new__(ca.ChainActorBuilder)
    b.config = ca.HandoffConfig(); b.node_of = {n.key: n for n in nodes}; b.roles = roles; b.points = points
    b.observation_of = {n.key: {"bbox": list(n._bbox), "orientation_axis_ratio": n._axis_ratio} for n in nodes}
    b.image_size_of = {"camera_ring_front": (2272, 3504), "camera_ring_rear": (2272, 3504)}; b.unassigned = []; b.chains = []
    return b


def _cloud(center, n=400, spread=(2.0, 0.8, 0.6)):
    rng = np.random.default_rng(0)
    return np.asarray(center) + rng.uniform(-1, 1, size=(n, 3)) * np.asarray(spread)


def test_fusion_prefers_anchors_and_reliable_geometry() -> None:
    anchor = _Node((3, "camera_ring_front", 1), (10.0, 0.0, -1.5), 500, IDENTITY_ANCHOR)
    support = _Node((3, "camera_ring_rear", 2), (13.0, 0.5, -1.5), 30, ASSOCIATION_SUPPORT, plausible=False)
    truncated = _Node((3, "camera_ring_front", 3), (12.0, 0.0, -1.5), 600, IDENTITY_ANCHOR, bbox=(0, 500, 900, 800))  # touches the border
    points = {anchor.key: _cloud(anchor.center_world0), support.key: _cloud(support.center_world0, 30), truncated.key: _cloud(truncated.center_world0)}
    b = _builder([anchor, support, truncated], {anchor.key: _Role(IDENTITY_ANCHOR), support.key: _Role(ASSOCIATION_SUPPORT), truncated.key: _Role(IDENTITY_ANCHOR)}, points)
    state = b.fuse_frame(3, [anchor, support, truncated], 4.4, 0.0)
    assert state.n_anchor == 2 and state.n_support == 1 and state.n_reliable == 1   # the border-truncated anchor is not reliable
    assert abs(state.center[0] - 10.0) < 0.3 and state.cameras == ["camera_ring_front"]  # reliable node only; support ignored
    assert state.provenance == ca.MEASURED_ANCHOR and state.quality == "reliable" and state.position_sigma_m >= 0.3
    only_support = b.fuse_frame(3, [support], None, None)
    assert only_support.provenance == ca.MEASURED_SUPPORT and only_support.quality == "support"


def test_motion_policy_queued_then_moving_vs_drift() -> None:
    b = _builder([], {}, {})
    def states(xs):
        return [ca.ActorState(frame=i, center=[x, 0.0, -1.5], yaw=0.0, provenance=ca.MEASURED_ANCHOR, n_anchor=1) for i, x in enumerate(xs)]
    # waits 20 frames then accelerates to 8 m/s: dynamic, queued_then_moving
    queued = states([3.7] * 20 + list(3.7 + 0.8 * np.arange(1, 21)))
    m = b.classify_motion(queued, 4.4)
    assert m["state"] == "dynamic" and m["subcategory"] == "queued_then_moving" and "displacement" in m["dynamic_by"]
    # centroid drift bounded by the vehicle length (progressive un-occlusion) with jitter: static
    rng = np.random.default_rng(1)
    drift = states(list(np.linspace(0, 3.5, 40) + rng.normal(0, 0.15, 40)))
    assert b.classify_motion(drift, 4.4)["state"] == "static"
    # short fast chain (4 frames at 10 m/s) has insufficient evidence: static but flagged
    short = states([0.0, 1.0, 2.0, 3.0])
    ms = b.classify_motion(short, 4.4)
    assert ms["state"] == "static" and ms["evidence"] == "insufficient"
    # a 6-frame crossing car at 9 m/s is dynamic through the sustained-segment rule
    crossing = states(list(0.9 * np.arange(6)))
    mc = b.classify_motion(crossing, 4.4)
    assert mc["state"] == "dynamic" and mc["dynamic_by"] == ["sustained_segment"]


def test_yaw_has_no_pi_flips_and_static_chains_hold_one_yaw() -> None:
    b = _builder([], {}, {})
    states = [ca.ActorState(frame=i, center=[8.0 * i * 0.1 * 10 / 10, 0.0, -1.5], yaw=float("nan"), provenance=ca.MEASURED_ANCHOR, n_anchor=1) for i in range(12)]
    # reliable box axes alternate between 0 and pi (PCA sign ambiguity)
    nodes_by_frame = {}
    for i in range(12):
        n = _Node((i, "camera_ring_front", 1), (i * 0.8, 0.0, -1.5), 500, IDENTITY_ANCHOR, yaw=0.0 if i % 2 == 0 else math.pi)
        nodes_by_frame[i] = [n]; b.observation_of[n.key] = {"bbox": [500, 500, 900, 800], "orientation_axis_ratio": 0.2}; b.roles[n.key] = _Role(IDENTITY_ANCHOR)
    motion = {"state": "dynamic", "segments": []}
    b.assign_yaw(states, nodes_by_frame, motion, {0: 0.0})
    yaws = np.array([s.yaw for s in states])
    assert np.all(np.abs(np.diff(yaws)) < math.pi / 2) and np.all(np.abs(yaws) < 0.3)   # aligned with +x motion, no flips
    static_states = [ca.ActorState(frame=i, center=[5.0, 2.0, -1.5], yaw=float("nan"), provenance=ca.MEASURED_ANCHOR, n_anchor=1) for i in range(5)]
    b.assign_yaw(static_states, {i: nodes_by_frame[i] for i in range(5)}, {"state": "static", "segments": []}, {0: 0.2})
    assert len({round(s.yaw, 6) for s in static_states}) == 1 and static_states[0].yaw_source == "reliable_box_constant"


def test_box_projection_and_semantic_refinement() -> None:
    K = np.eye(4); K[0, 0] = K[1, 1] = 100.0; K[0, 2] = K[1, 2] = 50.0
    entry = {"camtoworld": np.eye(4).tolist(), "intrinsics": K.tolist(), "width": 100, "height": 100}
    corners = ca.box_corners([0.0, 0.0, 10.0], 0.0, (4.0, 1.8, 1.5))      # box 10 m in front of the camera (z forward)
    hull = ca.project_hull(corners, entry)
    assert hull is not None and hull.any() and hull[50, 50]
    behind = ca.project_hull(ca.box_corners([0.0, 0.0, -10.0], 0.0, (4.0, 1.8, 1.5)), entry)
    assert behind is None
    semantic = np.zeros((100, 100), np.uint8); semantic[45:56, 40:61] = 13
    refined, how = ca.refine_with_semantics(hull, semantic, ca.HandoffConfig())
    assert how == "hull_and_semantics" and refined.sum() <= hull.sum() and refined[50, 50]
    kept, how2 = ca.refine_with_semantics(hull, np.zeros((100, 100), np.uint8), ca.HandoffConfig())
    assert how2 == "hull_only_semantic_miss" and kept.sum() == hull.sum()
