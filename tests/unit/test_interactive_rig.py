from types import SimpleNamespace

import numpy as np

from splatpilot.runtime.rig import CameraRig


NAMES = ("front_camera", "front_left_camera", "front_right_camera", "left_camera", "right_camera", "back_camera")


def _yaw(degrees: float) -> np.ndarray:
    angle = np.radians(degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    result = np.eye(4)
    result[:3, :3] = ((cosine, 0, sine), (0, 1, 0), (-sine, 0, cosine))
    return result


def _frames(timestamp: float = 0.0):
    poses = {
        "front_camera": _yaw(0), "front_left_camera": _yaw(-45),
        "front_right_camera": _yaw(45), "left_camera": _yaw(-90),
        "right_camera": _yaw(90), "back_camera": _yaw(180),
    }
    poses["front_camera"][:3, 3] = (0, 0, 1)
    poses["back_camera"][:3, 3] = (0, 0, -1)
    return tuple(SimpleNamespace(camera_name=name, timestamp=timestamp, world_from_camera=pose.tolist()) for name, pose in poses.items())


def test_rig_is_vehicle_centered_and_reconstructs_all_six_packaged_poses() -> None:
    frames = _frames()
    rig = CameraRig.derive(frames)
    assert not np.allclose(rig.ego_from_camera["front_camera"], np.eye(4))
    for frame in frames:
        np.testing.assert_allclose(
            rig.world_from_camera(rig.initial_world_from_ego, frame.camera_name),
            frame.world_from_camera, atol=1e-12,
        )


def test_rig_serialization_preserves_extrinsics(tmp_path) -> None:
    rig = CameraRig.derive(_frames())
    path = tmp_path / "camera_rig.json"
    rig.write(path)
    loaded = CameraRig.load(path)
    np.testing.assert_array_equal(loaded.initial_world_from_ego, rig.initial_world_from_ego)
    for name in NAMES:
        np.testing.assert_array_equal(loaded.ego_from_camera[name], rig.ego_from_camera[name])
