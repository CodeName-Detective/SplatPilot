"""Synthetic unit tests for the reconstructed KITScenes actor extraction."""

import json
from pathlib import Path

import numpy as np
import pytest

from splatpilot.datasets.kitscenes.preprocessing.actor_extraction import ActorExtractionConfig, VERSION
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.box3d import estimate_box, is_plausible, principal_yaw
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.candidates import build_candidates
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.config import Box3DConfig, CandidateConfig, LinkConfig, SegmentConfig, SelectionConfig, Tracking2DConfig
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.export import export_instances, select_actors
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.geometry import (
    lidar_to_base, points_in_mask, pose_from_center_yaw, project_to_camera, raw_world_from_world0, rotation_z,
    transform_point, transform_yaw, world0_from_frame,
)
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.instances import Detection, load_detections, mask_to_rle, rle_to_mask
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.lidar_association import associate_mask, dbscan_1d, select_cluster
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.linking import connected_components, link_candidates, mutual_best, score_pair, step_velocity
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.segments import build_segments, split_observations
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.tracking_2d import Track2D, association_cost, box_iou, track_camera
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.tracklets import build_tracklets, motion_statistics
from splatpilot.datasets.kitscenes.preprocessing.actors import validate_actor_annotations

CFG = ActorExtractionConfig()


def _det(frame, local_id, x0, y0, x1, y1, camera="camera_ring_front", score=0.9):
    return Detection(frame, camera, local_id, 58, score, (float(x0), float(y0), float(x1), float(y1)), "", 100, 200)


# ------------------------------------------------------------------ masks / instances
def test_rle_round_trip_and_malformed_instances(tmp_path: Path) -> None:
    mask = np.zeros((6, 9), dtype=bool)
    mask[1:4, 2:7] = True
    encoded = mask_to_rle(mask)
    assert np.array_equal(rle_to_mask(encoded, 6, 9), mask)
    with pytest.raises(ValueError, match="malformed RLE"):
        rle_to_mask(mask_to_rle(np.ones((10, 10), dtype=bool)), 3, 3)
    seq = tmp_path / "seq"
    folder = seq / "processed" / "seamseg_instances" / "camera_ring_front"
    folder.mkdir(parents=True)
    payload = {"image_info": {"rel_path": "0000000000.jpg", "original_size": [6, 9]}, "instances": [
        {"id": 3, "class": 58, "objectness": 0.7, "bbox": [2, 1, 7, 4], "mask_rle": encoded},
        {"id": 1, "class": 48, "objectness": 0.9, "bbox": [0, 0, 1, 1], "mask_rle": encoded},
    ]}
    (folder / "0000000000.json").write_text(json.dumps(payload))
    cars = load_detections(seq, "camera_ring_front", 0, class_id=58)
    assert [d.local_id for d in cars] == [3] and cars[0].mask().sum() == 15
    assert [d.local_id for d in load_detections(seq, "camera_ring_front", 0, class_id=None)] == [1, 3]
    (folder / "0000000001.json").write_text(json.dumps({"image_info": {"rel_path": "0000000001.jpg", "original_size": [6, 9]}, "instances": [{"id": 0}]}))
    with pytest.raises(ValueError, match="malformed SeamSeg instance"):
        load_detections(seq, "camera_ring_front", 1, class_id=58)
    (folder / "0000000002.json").write_text(json.dumps({"image_info": {"rel_path": "x.jpg", "original_size": [6, 9]}, "instances": []}))
    with pytest.raises(ValueError, match="10-digit frame number"):
        load_detections(seq, "camera_ring_front", 2, class_id=58)
    with pytest.raises(FileNotFoundError):
        load_detections(seq, "camera_ring_front", 7, class_id=58)


# ------------------------------------------------------------------ geometry
def test_projection_and_lidar_extrinsics() -> None:
    T_cam_to_base = np.eye(4)
    T_cam_to_base[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)  # camera z = base x
    K = np.array([[100.0, 0, 50.0], [0, 100.0, 40.0], [0, 0, 1]])
    points = np.array([[10.0, 0.0, 0.0], [10.0, -1.0, 0.0], [-5.0, 0.0, 0.0], [10.0, 0.0, 0.5]])
    uv, depth, in_front = project_to_camera(points, T_cam_to_base, K, min_depth=0.1)
    assert in_front.tolist() == [True, True, False, True]
    np.testing.assert_allclose(uv[0], [50.0, 40.0])
    np.testing.assert_allclose(uv[1], [60.0, 40.0])  # base -y is camera +x (right)
    np.testing.assert_allclose(uv[3], [50.0, 35.0])  # base +z is camera -y (up)
    np.testing.assert_allclose(depth[:2], [10.0, 10.0])
    mask = np.zeros((80, 100), dtype=bool)
    mask[30:45, 45:56] = True
    selected = points_in_mask(uv, in_front, mask)
    assert selected.tolist() == [True, False, False, True]
    # unrounded bound: u = -0.4 rounds to 0 but is outside the image
    uv_edge = np.array([[-0.4, 40.0], [0.4, 40.0], [99.6, 40.0]])
    edge_mask = np.ones((80, 100), dtype=bool)
    assert points_in_mask(uv_edge, np.array([True, True, True]), edge_mask).tolist() == [False, True, True]
    # non-identity LiDAR extrinsic: translated and rotated sensor
    T_lidar = np.eye(4)
    T_lidar[:3, :3] = rotation_z(np.pi / 2)
    T_lidar[:3, 3] = [1.0, 2.0, 3.0]
    np.testing.assert_allclose(lidar_to_base(np.array([[1.0, 0.0, 0.0]]), T_lidar), [[1.0, 3.0, 3.0]], atol=1e-12)
    with pytest.raises(ValueError):
        lidar_to_base(np.zeros((1, 3)), np.eye(3))


def test_world0_convention_and_raw_world_round_trip() -> None:
    T0 = pose_from_center_yaw([5.0, -2.0, 0.1], 0.3)
    Tf = pose_from_center_yaw([9.0, 1.0, 0.2], 0.9)
    T_world0 = world0_from_frame(T0, Tf)
    center_base = np.array([12.0, 3.0, -1.5])
    expected = np.linalg.inv(T0) @ Tf @ np.r_[center_base, 1.0]
    np.testing.assert_allclose(transform_point(T_world0, center_base), expected[:3], atol=1e-12)
    yaw0 = transform_yaw(T_world0, 1.1)
    R = np.linalg.inv(T0[:3, :3]) @ Tf[:3, :3] @ rotation_z(1.1)
    assert abs(((yaw0 - np.arctan2(R[1, 0], R[0, 0])) + np.pi) % (2 * np.pi) - np.pi) < 1e-12
    T_actor_world0 = pose_from_center_yaw(transform_point(T_world0, center_base), yaw0)
    T_raw = raw_world_from_world0(T0, T_actor_world0)
    np.testing.assert_allclose(T_raw[:3, 3], (Tf @ np.r_[center_base, 1.0])[:3], atol=1e-12)


# ------------------------------------------------------------------ box estimation
def test_box_estimator_recovers_oriented_box_and_plausibility() -> None:
    rng = np.random.default_rng(3)
    local = np.column_stack([rng.uniform(-2.0, 2.0, 4000), rng.uniform(-0.9, 0.9, 4000), rng.uniform(-0.7, 0.7, 4000)])
    yaw = 0.6
    world = (rotation_z(yaw) @ local.T).T + np.array([10.0, 5.0, -1.0])
    box = estimate_box(world, Box3DConfig())
    assert abs(((box.yaw - yaw) + np.pi) % np.pi) < 0.02 or abs(((box.yaw - yaw) + np.pi) % np.pi - np.pi) < 0.02
    np.testing.assert_allclose(box.size, [4.0 * 0.96, 1.8 * 0.96, 1.4 * 0.96], atol=0.08)
    np.testing.assert_allclose(box.center, [10.0, 5.0, -1.0], atol=0.05)
    assert is_plausible(box.size, Box3DConfig())
    assert not is_plausible([8.0, 1.5, 1.4], Box3DConfig()) and not is_plausible([4.0, 1.5, 0.5], Box3DConfig())
    assert abs(principal_yaw(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])) - np.pi / 4) < 1e-9
    with pytest.raises(ValueError):
        estimate_box(np.zeros((1, 3)), Box3DConfig())


# ------------------------------------------------------------------ clustering / association
def test_dbscan_1d_core_border_noise_and_cluster_selection() -> None:
    depths = np.concatenate([10.0 + 0.05 * np.arange(11), [25.0, 25.1, 30.0]])  # 11 dense points, 3 stragglers
    labels = dbscan_1d(depths, eps=0.4, min_samples=10)
    assert labels[:11].tolist() == [0] * 11 and labels[11:].tolist() == [-1, -1, -1]
    labels = dbscan_1d(depths, eps=0.4, min_samples=3)
    assert len(set(labels[:11])) == 1 and labels[11] == labels[12] and labels[11] != labels[0] and labels[13] == -1
    # a border point within eps of two clusters joins the one expanded first (lowest point index)
    values = np.array([1.0, 1.1, 1.2, 1.3, 0.65, 0.0, 0.1, 0.2, 0.3])
    labels = dbscan_1d(values, eps=0.36, min_samples=4)
    assert labels.tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1]
    # a bridging core point merges both groups
    assert len(set(dbscan_1d(np.array([0.0, 0.1, 0.2, 0.55, 0.9, 1.0, 1.1]), eps=0.36, min_samples=3))) == 1
    assert dbscan_1d(np.zeros(0), 0.4, 10).size == 0
    assert select_cluster(depths, CFG.cluster).tolist() == list(range(11))
    assert select_cluster(np.array([1.0, 50.0]), CFG.cluster).size == 0


def test_mask_association_counts_points_and_depths() -> None:
    T_cam_to_base = np.eye(4)
    T_cam_to_base[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    calibration = {"T_to_reference": T_cam_to_base.tolist(),
                   "intrinsics": {"focal_length": 100.0, "principal_point_u": 50.0, "principal_point_v": 40.0}}
    mask = np.zeros((80, 100), dtype=bool)
    mask[35:46, 45:56] = True
    points = np.array([[10.0, 0.0, 0.0], [12.0, 0.0, 0.0], [10.0, -5.0, 0.0], [-3.0, 0.0, 0.0]])
    association = associate_mask(points, mask, calibration, CFG.association)
    assert association.mask_indices.tolist() == [0, 1]
    np.testing.assert_allclose(association.depths, [10.0, 12.0])


# ------------------------------------------------------------------ 2D tracking
def test_tracking_cost_gate_and_hungarian_matching() -> None:
    cfg = Tracking2DConfig()
    a, b = _det(0, 0, 0, 0, 100, 50), _det(1, 0, 10, 0, 110, 50)
    assert abs(box_iou(a.bbox, b.bbox) - 90 / 110) < 1e-12
    assert association_cost(a, b, cfg) == pytest.approx((1 - 90 / 110) + 0.25 * 10 / np.hypot(100, 50))
    far = _det(1, 1, 500, 0, 600, 50)
    assert association_cost(a, far, cfg) is None  # gate on normalized centre distance
    exact_gate = _det(1, 2, 0, 0, 40, 30)  # diag 50, centre distance 62.5 vs track diag 111.8 -> 0.559 ok
    assert association_cost(a, exact_gate, cfg) is not None

    frames = {
        0: [_det(0, 0, 0, 0, 100, 50), _det(0, 1, 300, 0, 400, 50)],
        1: [_det(1, 0, 305, 0, 405, 50), _det(1, 1, 5, 0, 105, 50)],
        2: [],  # gap frame
        3: [_det(3, 0, 12, 0, 112, 50), _det(3, 1, 900, 0, 950, 50)],
        4: [_det(4, 0, 15, 0, 115, 50)],
    }
    tracks = track_camera(frames, "camera_ring_front", cfg)
    members = [[(o.frame, o.local_id) for o in t.observations] for t in tracks]
    assert members == [[(0, 0), (1, 1), (3, 0), (4, 0)], [(0, 1), (1, 0)], [(3, 1)]]
    assert [t.track_id for t in tracks] == [0, 1, 2]
    # track older than the maximum gap is not matchable any more
    frames2 = {0: [_det(0, 0, 0, 0, 100, 50)], 3: [_det(3, 0, 0, 0, 100, 50)]}
    assert len(track_camera(frames2, "camera_ring_front", cfg)) == 2
    with pytest.raises(ValueError):
        track_camera({0: [_det(1, 0, 0, 0, 1, 1)]}, "camera_ring_front", cfg)


# ------------------------------------------------------------------ tracklets / segments / links
def _obs(frame, x, plausible=True, camera="camera_ring_front", sid=0, size=(4.0, 1.8, 1.5)):
    return {"frame": frame, "camera": camera, "seamseg_id": sid, "class": 58, "score": 1.0, "bbox": [0, 0, 1, 1],
            "mask_points": 30, "cluster_points": 20, "cluster_depth_median": 10.0,
            "center_base": [x, 0.0, 0.0], "center_world0": [x, 0.0, 0.0], "size": list(size),
            "yaw_base": 0.0, "yaw_world0": 0.0, "plausible": plausible}


def test_motion_statistics_tracklets_and_segment_splitting() -> None:
    obs = [_obs(0, 0.0), _obs(1, 1.0), _obs(3, 3.0), _obs(4, 10.0), _obs(5, 11.0)]
    stats = motion_statistics(obs)
    assert stats["motion_median"] == pytest.approx(1.0) and stats["motion_max"] == pytest.approx(7.0)
    assert motion_statistics(obs[:1]) == {"motion_median": None, "motion_p90": None, "motion_max": None}
    track = Track2D(0, "camera_ring_front", 58, [_det(f, 0, 0, 0, 1, 1) for f in (0, 1, 2, 3, 4, 5)])
    by_track_frame = {(0, o["frame"]): o for o in obs}
    tracklets = build_tracklets([track], by_track_frame)
    assert tracklets[0]["n_3d"] == 5 and tracklets[0]["first_frame"] == 0 and tracklets[0]["last_frame"] == 5
    groups = split_observations(obs, SegmentConfig())
    assert [[o["frame"] for o in g] for g in groups] == [[0, 1, 3], [4, 5]]
    segments = build_segments(tracklets, SegmentConfig())
    assert [s["n_obs"] for s in segments] == [3, 2] and segments[1]["source_segment_index"] == 1
    assert segments[0]["displacement_m"] == pytest.approx(3.0) and segments[0]["path_length_m"] == pytest.approx(3.0)
    assert segments[0]["segment_id"] == 0 and segments[1]["segment_id"] == 1


def test_linking_scores_gates_mutual_best_and_components() -> None:
    cfg = LinkConfig()
    A = {"segment_id": 0, "camera": "c", "source_track_id": 1, "first_frame": 0, "last_frame": 4, "n_obs": 5,
         "observations": [_obs(f, float(f)) for f in range(5)]}
    B = {"segment_id": 1, "camera": "c", "source_track_id": 2, "first_frame": 6, "last_frame": 9, "n_obs": 4,
         "observations": [_obs(f, float(f) + 0.1) for f in range(6, 10)]}
    np.testing.assert_allclose(step_velocity(A["observations"], tail=True, window=7), [1.0, 0.0, 0.0])
    record = score_pair(A, B, cfg)
    assert record["gap"] == 2 and record["forward_error"] == pytest.approx(0.1) and record["backward_error"] == pytest.approx(0.1)
    assert record["score"] == pytest.approx(0.5 * 0.1 + 0.5 * 0.1 + 0.0 + 0.02 * 2)
    assert score_pair(B, A, cfg) is None  # B ends after A starts
    short = dict(B, n_obs=2, observations=B["observations"][:2])
    assert score_pair(A, short, cfg) is None  # minimum observations gate
    late = dict(B, first_frame=30, last_frame=33, observations=[_obs(f, float(f)) for f in range(30, 34)])
    assert score_pair(A, late, cfg) is None  # gap gate
    other_cam = dict(B, camera="d")
    assert score_pair(A, other_cam, cfg) is None
    C = {"segment_id": 2, "camera": "c", "source_track_id": 3, "first_frame": 6, "last_frame": 9, "n_obs": 4,
         "observations": [_obs(f, float(f) + 0.5) for f in range(6, 10)]}
    candidates = link_candidates([A, B, C], cfg)
    assert [(c["A"], c["B"]) for c in candidates] == [(0, 1), (0, 2)]
    mutual = mutual_best(candidates)
    assert [(c["A"], c["B"]) for c in mutual] == [(0, 1)]
    assert connected_components([0, 1, 2], mutual, cfg) == [[0, 1], [2]]
    rejected = [dict(mutual[0], score=0.9)]
    assert connected_components([0, 1, 2], rejected, cfg) == [[0], [1], [2]]


def test_candidates_stable_size_ready_rule_order_and_export() -> None:
    seg_cfg = SegmentConfig()
    moving = [_obs(f, 1.2 * f, plausible=(f % 2 == 0), size=(4.0 + 0.1 * f, 1.8, 1.5)) for f in range(8)]
    parked = [_obs(f, 0.05 * f, plausible=True, camera="camera_ring_rear", sid=5) for f in range(8)]
    tiny = [_obs(f, 3.0 * f, plausible=False) for f in range(3)]
    segments = [
        {"segment_id": 0, "camera": "camera_ring_front", "source_track_id": 0, "first_frame": 0, "last_frame": 7, "n_obs": 8, "observations": moving},
        {"segment_id": 1, "camera": "camera_ring_rear", "source_track_id": 1, "first_frame": 0, "last_frame": 7, "n_obs": 8, "observations": parked},
        {"segment_id": 2, "camera": "camera_ring_front", "source_track_id": 2, "first_frame": 0, "last_frame": 2, "n_obs": 3, "observations": tiny},
    ]
    candidates = build_candidates(segments, [[2], [1], [0]], CandidateConfig())
    assert [c["component_segments"] for c in candidates] == [[0], [1], [2]]  # ready first, then by n_obs
    ready = candidates[0]
    np.testing.assert_allclose(ready["stable_size"], [np.median([4.0, 4.2, 4.4, 4.6]), 1.8, 1.5])
    assert ready["ready_for_poc"] and ready["poc_actor_id"] == 0 and ready["n_plausible"] == 4
    assert candidates[1]["ready_for_poc"] is False and candidates[1]["poc_actor_id"] is None  # displacement < 1
    assert candidates[2]["stable_size"] is None and candidates[2]["poc_actor_id"] is None

    selected = select_actors(candidates, SelectionConfig())
    assert [c["component_segments"] for c in selected] == [[0]]
    T0 = pose_from_center_yaw([100.0, 50.0, 0.0], 0.5)
    instances, mapping = export_instances(selected, T0, SelectionConfig())
    validate_actor_annotations(instances)
    assert list(instances) == ["0"] and mapping[0]["poc_actor_id"] == 0 and mapping[0]["actor_id"] == 0
    annotation = instances["0"]["frame_annotations"]
    assert annotation["frame_idx"] == list(range(8)) and annotation["box_size"][0] == pytest.approx(ready["stable_size"])
    # historical heading convention: box +x points against the +x travel direction -> yaw pi
    np.testing.assert_allclose(annotation["obj_to_world"][3], raw_world_from_world0(T0, pose_from_center_yaw([3.6, 0, 0], np.pi)))
    forward, _ = export_instances(selected, T0, SelectionConfig(heading="forward"))
    np.testing.assert_allclose(forward["0"]["frame_annotations"]["obj_to_world"][3], raw_world_from_world0(T0, pose_from_center_yaw([3.6, 0, 0], 0.0)))
    # contiguous remapping of non-contiguous poc ids
    two = [dict(ready, poc_actor_id=5), dict(ready, poc_actor_id=9)]
    instances, mapping = export_instances(two, np.eye(4), SelectionConfig())
    assert list(instances) == ["0", "1"] and [m["poc_actor_id"] for m in mapping] == [5, 9]


def test_config_is_versioned_and_serializable() -> None:
    data = CFG.to_dict()
    assert data["version"] == VERSION and data["tracking"]["gate_center_distance"] == 1.25
    json.dumps(data)
