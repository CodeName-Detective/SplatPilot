"""CPU-only tests of the lateral-shift evaluation logic and the rendering-script helpers."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from splatpilot.evaluation.lateral_shift import (
    Acceptance, SceneEvaluation, apply_acceptance, failure_modes, lateral_shift, project_cloud, sample_timestamps,
    save_evaluation, warp_consistency,
)

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(t, camera, offset, warp=30.0, sharp=1.0, holes=0.0, depth=None):
    return {"t": t, "camera": camera, "offset_m": offset, "warp_psnr": warp, "sharpness_rel": sharp, "holes": holes,
            "depth_err": depth}


def test_lateral_shift_moves_along_vehicle_x() -> None:
    T = lateral_shift(-1.5)
    assert T[0, 3] == -1.5 and np.allclose(T[:3, :3], np.eye(3)) and np.allclose(T[1:3, 3], 0)


def test_acceptance_rule_thresholds_and_trusted_depth() -> None:
    rule = Acceptance()
    assert rule.acceptable(_row(0, "front_camera", 1, warp=24.0), None)
    assert not rule.acceptable(_row(0, "front_camera", 1, warp=23.9), None)
    assert not rule.acceptable(_row(0, "front_camera", 1, holes=0.02), None)
    assert not rule.acceptable(_row(0, "front_camera", 1, sharp=0.59), None)
    assert not rule.acceptable(_row(0, "front_camera", 1, sharp=1.31), None)
    # depth applies only when the on-path LiDAR error is trustworthy (<= 10 %)
    assert not rule.acceptable(_row(0, "front_camera", 1, depth=0.30), 0.05)
    assert rule.acceptable(_row(0, "front_camera", 1, depth=0.30), 0.20)
    assert rule.acceptable(_row(0, "front_camera", 1, depth=0.09), 0.04)


def test_limits_stop_at_first_unacceptable_shift_and_strict_is_min_over_time() -> None:
    offsets = [0.5, 1.0, 2.0]
    result = SceneEvaluation("scene", timestamps=[0.0, 1.0], cameras=["front_camera"], offsets=offsets)
    for t in (0.0, 1.0):
        result.rows.append(_row(t, "front_camera", 0.0, warp=99.0))
        for o in offsets:
            result.rows.append(_row(t, "front_camera", o, warp=20.0 if (t == 1.0 and o == 2.0) else 30.0))
            # left side: 1.0 m fails at t=0, but 2.0 m passes again; the limit must still stop at 0.5 m
            result.rows.append(_row(t, "front_camera", -o, warp=20.0 if (t == 0.0 and o == 1.0) else 30.0))
    limits = apply_acceptance(result)["front_camera"]
    assert limits["right_m"]["per_timestamp"] == [2.0, 1.0] and limits["right_m"]["strict"] == 1.0
    assert limits["right_m"]["typical"] == 1.5
    assert limits["left_m"]["per_timestamp"] == [0.5, 2.0] and limits["left_m"]["strict"] == 0.5
    assert limits["left_m"]["first_unacceptable_per_timestamp"] == [1.0, None]
    assert limits["on_path_acceptable"] is True
    assert failure_modes(result)["front_camera"]["inconsistent_geometry"] == 2


def test_save_evaluation_is_atomic_json(tmp_path: Path) -> None:
    result = SceneEvaluation("scene", timestamps=[0.0], cameras=["front_camera"], offsets=[1.0],
                             rows=[_row(0.0, "front_camera", 0.0, warp=99.0), _row(0.0, "front_camera", 1.0),
                                   _row(0.0, "front_camera", -1.0)])
    limits = apply_acceptance(result)
    target = tmp_path / "out" / "scene.json"
    save_evaluation(result, limits, failure_modes(result), target)
    data = json.loads(target.read_text())
    assert data["limits"]["front_camera"]["left_m"]["strict"] == 1.0 and data["acceptance"]["warp_psnr_min"] == 24.0
    assert not list(target.parent.glob("*.tmp"))


def test_sample_timestamps_fixed_protocol() -> None:
    assert sample_timestamps([i * 0.1 for i in range(50)], 3) == pytest.approx([0.5, 2.4, 4.4])   # indices round(0.1*49)=5, round(24.5)=24 (round half to even), round(44.1)=44


def test_warp_consistency_identity_is_perfect() -> None:
    H, W = 40, 60
    K = np.array([[50.0, 0, W / 2], [0, 50.0, H / 2], [0, 0, 1]])
    rng = np.random.default_rng(0)
    rgb = rng.random((H, W, 3)).astype(np.float32)
    depth = np.full((H, W), 10.0, np.float32)
    pose = np.eye(4)
    out = warp_consistency(rgb, depth, pose, rgb, depth, pose, K)
    assert out["warp_l1"] < 1e-6 and out["warp_visible"] > 0.9


def test_project_cloud_nearest_point_wins() -> None:
    K = np.array([[10.0, 0, 5], [0, 10.0, 5], [0, 0, 1]])
    xyz = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 20.0]])
    depth = project_cloud(xyz, np.eye(4), K, 11, 11, splat=0)
    assert depth[5, 5] == pytest.approx(5.0) and (depth > 0).sum() == 1


def test_sweep_offsets_round_trip() -> None:
    sweep = _load_script("render_lateral_sweep").sweep_offsets(1.0, 0.5)
    assert sweep == [0.0, 0.5, 1.0, 0.5, 0.0, -0.5, -1.0, -0.5, 0.0]


def test_counterfactual_pose_shifts_along_actor_lateral_axis() -> None:
    module = _load_script("render_actor_counterfactual")
    yaw = np.radians(90)
    pose = np.eye(4)
    pose[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    pose[:3, 3] = [10.0, 5.0, 0.0]
    shifted = module.counterfactual_pose(pose, 2.0)
    assert np.allclose(shifted[:3, 3], [10.0, 7.0, 0.0]) and np.allclose(shifted[:3, :3], pose[:3, :3])
    assert module.smoothstep(-1) == 0.0 and module.smoothstep(0.5) == 0.5 and module.smoothstep(2) == 1.0
