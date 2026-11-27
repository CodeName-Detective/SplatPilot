from types import SimpleNamespace

import numpy as np

from splatpilot.interactive.controls import ControlCommand
from splatpilot.interactive.driver import InteractiveDriver, SURROUND_CAMERAS
from splatpilot.runtime.rig import CameraRig
from splatpilot.runtime.world_state import WorldState


class RecordingRenderer:
    def __init__(self) -> None:
        self.requests = []

    def render(self, request):
        self.requests.append(request)
        return SimpleNamespace(rgb="rgb")


def _asset():
    frames = []
    base = np.eye(4)
    for index, name in enumerate(SURROUND_CAMERAS):
        pose = base.copy()
        pose[0, 3] = index * 0.1
        frames.append(SimpleNamespace(
            camera_name=name, timestamp=0.0, world_from_camera=pose.tolist(),
            intrinsics=np.eye(4).tolist(), width=640, height=360,
        ))
    rig = CameraRig(0.0, base, {frame.camera_name: np.asarray(frame.world_from_camera) for frame in frames})
    return SimpleNamespace(frames=tuple(frames), camera_rig=rig)


def test_front_driver_uses_world_state_and_preserves_override_default() -> None:
    asset, renderer = _asset(), RecordingRenderer()
    driver = InteractiveDriver(asset, renderer)
    moved = driver.step(ControlCommand(throttle=1.0), 0.1)
    assert moved.world_from_camera[2, 3] > 0.0
    assert renderer.requests[-1].actor_poses is None


def test_surround_uses_one_world_state_for_six_requests_and_forwards_overrides() -> None:
    asset, renderer = _asset(), RecordingRenderer()
    driver = InteractiveDriver(asset, renderer, view="surround")
    override = {"2": np.eye(4)}
    frame = driver.render_world_state(WorldState(np.eye(4), 0.0, override))
    assert tuple(frame.results) == SURROUND_CAMERAS
    assert len(renderer.requests) == 6
    assert {request.timestamp for request in renderer.requests} == {0.0}
    assert all(request.actor_poses is override for request in renderer.requests)


def test_reset_restores_pose_scene_time_and_kinematics() -> None:
    asset, renderer = _asset(), RecordingRenderer()
    driver = InteractiveDriver(asset, renderer)
    driver.step(ControlCommand(throttle=1.0), 0.1)
    reset = driver.step(ControlCommand(reset=True), 0.1)
    np.testing.assert_allclose(reset.world_from_ego, driver.rig.initial_world_from_ego)
    assert reset.world_state.scene_time == 0.0
    assert reset.state.speed == 0.0
