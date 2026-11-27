"""Experimental world-space physical association (offline; never touches production outputs)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.experimental.physical_chains import (
    ObservationNode, PhysicalChainConfig, associate_physical_chains, chain_report, load_observation_nodes,
)


def _node(frame, x, y, track, camera="camera_ring_front", seamseg_id=0, plausible=True, size=(4.3, 1.8, 1.5), depth=20.0):
    return ObservationNode(frame, camera, track, seamseg_id, np.array([x, y, 0.0]), depth, 100, np.array(size), plausible, 0.0, plausible)


def test_identity_switch_is_split_and_fragments_are_reunited() -> None:
    nodes = []
    # vehicle A: stationary far car at x=60 (2D track 14 for frames 0-24, track 1 afterwards)
    for f in range(0, 25):
        nodes.append(_node(f, 60.0 + 0.05 * f, 2.0, track=14, plausible=False))
    for f in range(25, 50):
        nodes.append(_node(f, 61.3 + 0.02 * (f - 25), 2.0, track=1, plausible=False))
    # vehicle B: near car driving at 0.5 m/frame from x=10, id switches every few frames, track 14 takes over at 40
    for f in range(0, 50):
        track = [7, 3, 23, 14][min(3, f // 13)]
        nodes.append(_node(f, 10.0 + 0.5 * f, 4.0, track=track, seamseg_id=1))
    chains = associate_physical_chains(nodes, PhysicalChainConfig())
    big = sorted([c for c in chains if len(c.nodes) >= 10], key=lambda c: c.position(0)[0])
    assert len(big) == 2
    near, far = big
    assert near.frames == list(range(50)) and far.frames == list(range(50))
    assert {n.track_id for n in near.nodes} == {7, 3, 23, 14} and {n.track_id for n in far.nodes} == {14, 1}
    # track 14 is split between the two physical vehicles
    assert all(n.center_world0[0] > 59 for n in far.nodes) and all(n.center_world0[0] < 40 for n in near.nodes)


def test_interleaved_duplicate_hypotheses_are_merged() -> None:
    # one vehicle measured by two cameras with a 2 m centroid offset -> per-frame pass may spawn two chains
    nodes = []
    for f in range(0, 30):
        nodes.append(_node(f, 5.0 + 0.8 * f, 0.0, track=1, camera="camera_ring_front"))
        if f % 2 == 0:
            nodes.append(_node(f, 7.0 + 0.8 * f, 0.2, track=9, camera="camera_ring_rear", seamseg_id=3))
    chains = associate_physical_chains(nodes, PhysicalChainConfig())
    assert len(chains) == 1 and len(chains[0].nodes) == 45
    # without the merge pass the co-observation may or may not be grouped; with it exactly one vehicle remains
    apart = [_node(f, 0.0, 0.0, track=1) for f in range(10)] + [_node(f, 0.0, 12.0, track=2, seamseg_id=1) for f in range(10)]
    assert len(associate_physical_chains(apart, PhysicalChainConfig())) == 2  # 12 m apart, never merged


def test_gap_limit_and_report_mapping(tmp_path: Path) -> None:
    nodes = [_node(f, 1.0 * f, 0.0, track=5) for f in range(0, 5)] + [_node(f, 1.0 * f, 0.0, track=5) for f in range(20, 25)]
    chains = associate_physical_chains(nodes, PhysicalChainConfig(max_gap_frames=10))
    assert sorted(len(c.nodes) for c in chains) == [5, 5]  # a 15-frame gap exceeds the one-second reach
    # report mapping through synthetic extraction artifacts
    obs = [{"frame": n.frame, "camera": n.camera, "seamseg_id": n.seamseg_id, "center_world0": n.center_world0.tolist(), "cluster_depth_median": 20.0,
            "cluster_points": 100, "size": [4.3, 1.8, 1.5], "plausible": True, "yaw_world0": 0.0, "orientation_axis_ratio": 0.1, "orientation_ambiguous": False} for n in nodes]
    (tmp_path / "car_3d_observations.json").write_text(json.dumps(obs))
    (tmp_path / "car_tracklets_2d.json").write_text(json.dumps({"camera_ring_front": [{"track_id": 5, "observations": [{"frame": n.frame, "local_id": n.seamseg_id} for n in nodes]}]}))
    (tmp_path / "car_3d_segments.json").write_text(json.dumps([{"segment_id": 0, "observations": [{"frame": n.frame, "camera": n.camera, "seamseg_id": n.seamseg_id} for n in nodes[:5]]},
                                                               {"segment_id": 1, "observations": [{"frame": n.frame, "camera": n.camera, "seamseg_id": n.seamseg_id} for n in nodes[5:]]}]))
    (tmp_path / "poc_actor_candidates.json").write_text(json.dumps([{"poc_actor_id": 3, "component_segments": [0, 1]}]))
    (tmp_path / "actor_selection.json").write_text(json.dumps({"selected": [{"poc_actor_id": 3, "actor_id": 0}]}))
    loaded = load_observation_nodes(tmp_path)
    assert len(loaded) == 10 and all(n.track_id == 5 for n in loaded)
    report = chain_report(associate_physical_chains(loaded), tmp_path, PhysicalChainConfig())
    assert len(report["chains"]) == 2 and all(c["candidates"] == ["3"] and c["actors"] == [0] for c in report["chains"])
    assert report["chains"][0]["track_ids"] == [5] and report["chains"][0]["n_plausible"] == 5
