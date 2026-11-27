"""Physical association V2: quality roles, anchor-only cannot-links, occupancy path (offline experiment)."""

from __future__ import annotations

import numpy as np

from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.experimental.physical_chains import ObservationNode, PhysicalChainConfig
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.experimental.physical_chains_v2 import (
    ASSOCIATION_SUPPORT, IDENTITY_ANCHOR, REMOVAL_ONLY, OccupancyConfig, QualityConfig, associate_v2, build_cannot_links_v2, classify_role,
)

RES = (2272, 3504)


def _node(frame, x, y, track, seamseg_id=0, camera="camera_ring_rear", points=500, size=(3.6, 1.6, 1.4), plausible=True, depth=15.0, axis_ratio=0.2):
    node = ObservationNode(frame, camera, track, seamseg_id, np.array([x, y, 0.0]), depth, points, np.array(size), plausible, 0.0, plausible)
    node.raw["axis_ratio"] = axis_ratio
    return node


def test_roles_sliver_is_removal_only_and_good_cluster_is_anchor() -> None:
    cfg = QualityConfig()
    sliver = _node(30, 12.0, 14.0, 32, points=38, size=(3.1, 0.34, 0.11), plausible=False)
    info = classify_role(sliver, bbox=(100, 100, 200, 160), resolution=RES, temporal_support=2, config=cfg)
    assert info.role == REMOVAL_ONLY and any("height" in r for r in info.reasons)
    good = _node(30, 10.0, 10.0, 27, points=600)
    info = classify_role(good, bbox=(100, 100, 400, 300), resolution=RES, temporal_support=1, config=cfg)
    assert info.role == IDENTITY_ANCHOR and info.strong_geometry
    # far, sparse or truncated measurements are support only
    far = _node(3, 80.0, 0.0, 5, points=45, size=(1.6, 0.9, 1.3), plausible=False, depth=81.0)
    assert classify_role(far, bbox=(100, 100, 150, 130), resolution=RES, temporal_support=2, config=cfg).role == ASSOCIATION_SUPPORT
    truncated = _node(3, 20.0, 0.0, 5, points=800)
    assert classify_role(truncated, bbox=(0, 900, 300, 1200), resolution=RES, temporal_support=2, config=cfg).role == ASSOCIATION_SUPPORT
    flicker = _node(3, 20.0, 0.0, 5, points=800)
    assert classify_role(flicker, bbox=(100, 100, 400, 300), resolution=RES, temporal_support=0, config=cfg).role == ASSOCIATION_SUPPORT


def _roles(nodes, overrides=None):
    cfg = QualityConfig()
    roles = {}
    for n in nodes:
        roles[n.key] = classify_role(n, bbox=(100, 100, 400, 300), resolution=RES, temporal_support=2, config=cfg)
    for key, role in (overrides or {}).items():
        roles[key].role = role
    return roles


def test_sliver_cannot_create_cannot_link_and_parked_fragments_reunite() -> None:
    nodes = []
    # parked car A observed frames 20-33 (track 27) and 34-49 (same track, after a one-frame detection hiccup)
    for f in range(20, 50):
        if f == 34:
            continue
        nodes.append(_node(f, 10.0 + 0.1 * np.sin(f), 10.0, 27, seamseg_id=1))
    # parked car B 8.5 m further along the row, frames 29-49 (track 32)
    for f in range(29, 50):
        nodes.append(_node(f, 18.5 + 0.1 * np.cos(f), 10.4, 32, seamseg_id=2, size=(6.4, 1.4, 1.6)))
    # a 38-point sliver at frame 30, 4.8 m from car A
    nodes.append(_node(30, 12.0, 14.0, 32, seamseg_id=26, points=38, size=(3.1, 0.34, 0.11), plausible=False))
    roles = _roles(nodes)
    assert roles[(30, "camera_ring_rear", 26)].role == REMOVAL_ONLY
    links, provenance, discarded = build_cannot_links_v2(nodes, roles, PhysicalChainConfig())
    assert discarded > 0 and all(roles[l.node_a].role == IDENTITY_ANCHOR and roles[l.node_b].role == IDENTITY_ANCHOR for l in links)
    assert not any((30, "camera_ring_rear", 26) in (l.node_a, l.node_b) for l in links)
    assert provenance and "quality_a" in provenance[0]
    points = {n.key: np.tile(n.center_world0, (20, 1)) + np.random.default_rng(1).normal(0, 0.4, (20, 3)) for n in nodes}
    diag: dict = {}
    chains = associate_v2(nodes, roles, points, PhysicalChainConfig(), QualityConfig(), OccupancyConfig(), diag)
    big = sorted([c for c in chains if len(c.nodes) >= 5], key=lambda c: c.position(c.frames[0])[0])
    assert len(big) == 2
    car_a, car_b = big
    assert {n.track_id for n in car_a.nodes} == {27} and car_a.frames == [f for f in range(20, 50) if f != 34]
    assert {n.track_id for n in car_b.nodes} == {32} and all(n.seamseg_id == 2 for n in car_b.nodes)
    assert diag["cannot_index"].conflicts(car_a, car_b)  # the two real parked cars stay cannot-linked
    assert all(n.key != (30, "camera_ring_rear", 26) for c in chains for n in c.nodes)  # the sliver belongs to no chain


def test_occupancy_path_merges_visibility_fragments_but_not_neighbours() -> None:
    # one parked car whose centroid drifts by 1.2 m between two visibility fragments separated by 12 frames
    nodes = [_node(f, 10.0, 10.0, 27, seamseg_id=1) for f in range(0, 10)] + [_node(f, 11.2, 10.1, 41, seamseg_id=3) for f in range(22, 32)]
    rng = np.random.default_rng(0)
    points = {n.key: np.array([[10.6, 10.0, 0.0]]) + rng.uniform([-1.8, -0.8, 0], [1.8, 0.8, 1.5], (40, 3)) for n in nodes}
    roles = _roles(nodes)
    diag: dict = {}
    chains = associate_v2(nodes, roles, points, PhysicalChainConfig(), QualityConfig(), OccupancyConfig(), diag)
    assert len(chains) == 1 and any(m["reason"] == "stationary_occupancy" for m in diag["merges"])
    # a neighbouring parked car 8 m away with its own footprint never merges
    nodes2 = nodes + [_node(f, 18.5, 10.4, 32, seamseg_id=2, size=(6.4, 1.4, 1.6)) for f in range(0, 32)]
    points2 = dict(points)
    for n in nodes2:
        if n.track_id == 32:
            points2[n.key] = np.array([[18.5, 10.4, 0.0]]) + rng.uniform([-3.2, -0.7, 0], [3.2, 0.7, 1.5], (40, 3))
    chains2 = associate_v2(nodes2, _roles(nodes2), points2, PhysicalChainConfig(), QualityConfig(), OccupancyConfig())
    assert len(chains2) == 2
