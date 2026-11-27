"""Motion-aware removal policy: association by V2 identity, class outcomes, unknown policies."""

from __future__ import annotations

import numpy as np
import pytest

from splatpilot.datasets.kitscenes.preprocessing import removal_policy as rp


def _chains():
    dyn = rp.ChainState(chain_id=1, motion_state="dynamic", node_keys={(0, "camera_ring_front", 7)}, candidate_labels={"1"}, lwh=(4.4, 1.8, 1.5),
                        poses={0: (np.array([10.0, 0.0, -1.0]), 0.0), 1: (np.array([11.0, 0.0, -1.0]), 0.0)})
    sta = rp.ChainState(chain_id=2, motion_state="static", node_keys={(0, "camera_ring_rear", 3)}, candidate_labels={"seg[17]"}, lwh=(4.4, 1.8, 1.5),
                        poses={f: (np.array([-40.0, 5.0, -1.0]), 0.0) for f in range(3)})
    return [dyn, sta]


def test_measured_and_box_association_use_v2_identity_not_track_ids() -> None:
    policy = rp.RemovalPolicy(_chains())
    assert policy.classify_measured({"frame": 0, "camera": "camera_ring_front", "seamseg_id": 7})[0] == rp.KNOWN_DYNAMIC
    assert policy.classify_measured({"frame": 0, "camera": "camera_ring_rear", "seamseg_id": 3})[0] == rp.KNOWN_STATIC
    assert policy.classify_measured({"frame": 5, "camera": "camera_ring_front", "seamseg_id": 7})[0] == rp.UNKNOWN
    assert policy.classify_box_actor({"poc_actor_id": 1, "component_segments": [34]})[0] == rp.KNOWN_DYNAMIC
    assert policy.classify_box_actor({"poc_actor_id": None, "component_segments": [17]})[0] == rp.KNOWN_STATIC
    assert policy.classify_box_actor({"poc_actor_id": None, "component_segments": [99]})[0] == rp.UNKNOWN
    assert rp.inventory_label({"poc_actor_id": None, "component_segments": [25, 28, 36]}) == "seg[25, 28, 36]"


def test_semantic_association_row_overlap_then_box_containment() -> None:
    policy = rp.RemovalPolicy(_chains())
    rows = np.arange(100, 140); xyz = np.tile(np.array([[10.0, 0.0, -1.0]]), (40, 1))
    klass, chain, how = policy.classify_semantic({"frame": 0}, rows, xyz, {1: np.arange(120, 200)})
    assert klass == rp.KNOWN_DYNAMIC and chain.chain_id == 1 and how.startswith("row_overlap 0.50")
    klass, chain, how = policy.classify_semantic({"frame": 1}, rows, xyz + np.array([1.0, 0.3, 0.0]), {})
    assert klass == rp.KNOWN_DYNAMIC and how.startswith("box_contain")
    klass, chain, how = policy.classify_semantic({"frame": 1}, rows, np.tile(np.array([[-40.0, 5.0, -1.0]]), (40, 1)), {})
    assert klass == rp.KNOWN_STATIC and chain.chain_id == 2
    assert policy.classify_semantic({"frame": 1}, rows, np.tile(np.array([[60.0, 30.0, -1.0]]), (40, 1)), {}) == (rp.UNKNOWN, None, "no_chain")


def test_unknown_policies_and_persistence() -> None:
    parked = [{"index": i, "frame": i, "xyz": np.array([[20.0, 3.0, -1.0], [20.4, 3.1, -1.0], [21.0, 3.3, -1.0]])} for i in range(12)]
    passing = [{"index": 100 + i, "frame": i, "xyz": np.array([[i * 3.0, -8.0, -1.0], [i * 3.0 + 0.3, -8.0, -1.0]])} for i in range(12)]
    policy = rp.RemovalPolicy(_chains(), rp.PolicyConfig(unknown_policy="persistence_keep"))
    flags = policy.persistence_keep_flags(parked + passing)
    assert all(flags[i] for i in range(12)) and not any(flags[100 + i] for i in range(12))
    assert policy.decide_unknown(True) == (rp.KEEP, "unknown:persistent_occupancy") and policy.decide_unknown(False) == (rp.REMOVE, "unknown:transient")
    assert rp.RemovalPolicy(_chains(), rp.PolicyConfig(unknown_policy="remove_all")).decide_unknown(True)[0] == rp.REMOVE
    assert rp.RemovalPolicy(_chains(), rp.PolicyConfig(unknown_policy="keep_all")).decide_unknown(False)[0] == rp.KEEP
    with pytest.raises(ValueError):
        rp.RemovalPolicy(_chains(), rp.PolicyConfig(unknown_policy="bogus"))


def test_plan_from_decisions_collects_only_removed_rows() -> None:
    decisions = [
        {"kind": "measured_cluster", "frame": 0, "decision": rp.REMOVE, "rows": np.array([1, 2, 3])},
        {"kind": "measured_cluster", "frame": 0, "decision": rp.KEEP, "rows": np.array([7, 8])},
        {"kind": "segformer_vehicle_cluster", "frame": 0, "decision": rp.REMOVE, "rows": np.array([3, 4])},
        {"kind": "segformer_vehicle_cluster", "frame": 2, "decision": rp.REMOVE, "rows": np.array([9])},
    ]
    plan = rp.plan_from_decisions(decisions, {0: 10, 2: 10})
    assert plan["measured_rows"][0].tolist() == [1, 2, 3] and plan["semantic_rows"][0].tolist() == [3, 4] and plan["semantic_rows"][2].tolist() == [9]
    assert 2 not in plan["measured_rows"]
