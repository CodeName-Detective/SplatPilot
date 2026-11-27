from types import SimpleNamespace

import numpy as np
import pytest

from splatpilot.interactive.driver import SURROUND_CAMERAS
from splatpilot.interactive.kinematics import KinematicConfig
from splatpilot.web.session import (
    DriveSession, SURROUND_VIEW, command_from_keys, encode_jpeg, scaled_config, to_bgr,
)

WIDTH, HEIGHT = 64, 32


class FakeRenderer:
    """Returns a CHW float image whose red channel encodes the camera index; records requests."""

    def __init__(self) -> None:
        self.requests = []

    def render(self, request):
        self.requests.append(request)
        index = SURROUND_CAMERAS.index(request.camera_name)
        rgb = np.zeros((3, request.height, request.width), dtype=np.float32)
        rgb[0] = index / 10.0
        return SimpleNamespace(rgb=rgb)


def _asset():
    frames = []
    for timestamp in (0.0, 1.0, 2.0):
        for index, name in enumerate(SURROUND_CAMERAS):
            pose = np.eye(4)
            pose[0, 3] = index * 0.1
            pose[2, 3] = timestamp
            frames.append(SimpleNamespace(
                camera_name=name, timestamp=timestamp, world_from_camera=pose.tolist(),
                intrinsics=np.eye(4).tolist(), width=WIDTH, height=HEIGHT,
            ))
    rig_frames = [frame for frame in frames if frame.timestamp == 0.0]
    from splatpilot.runtime.rig import CameraRig

    rig = CameraRig(0.0, np.eye(4), {frame.camera_name: np.asarray(frame.world_from_camera) for frame in rig_frames})
    return SimpleNamespace(
        frames=tuple(frames), camera_rig=rig, actor_ids=("0", "1"),
        manifest=SimpleNamespace(dataset=SimpleNamespace(scene_id="fake_scene")),
    )


def _session(tmp_path, **kwargs):
    renderer = FakeRenderer()
    asset = _asset()
    times = iter(np.arange(0.0, 100.0, 0.1))
    session = DriveSession(
        tmp_path / "fake_scene" / "renderer_asset",
        loader=lambda path, device: (asset, renderer), clock=lambda: float(next(times)), **kwargs,
    )
    return session, renderer


def test_command_from_keys_mapping() -> None:
    assert command_from_keys(["w"]).throttle == 1.0
    assert command_from_keys(["S"]).throttle == -1.0
    assert command_from_keys(["w", "s"]).throttle == 0.0
    assert command_from_keys(["a"]).steering == -1.0 and command_from_keys(["d"]).steering == 1.0
    assert command_from_keys(["x", "Shift", ""]) == command_from_keys([])
    assert command_from_keys(["w", "d"]) == command_from_keys(["W", "D", "q"])


def test_scaled_config_keeps_time_to_top_speed_and_clamps() -> None:
    base = KinematicConfig()
    doubled = scaled_config(base, 2.0)
    assert doubled.max_forward_speed == base.max_forward_speed * 2 and doubled.acceleration == base.acceleration * 2
    assert doubled.max_forward_speed / doubled.acceleration == pytest.approx(base.max_forward_speed / base.acceleration)
    assert scaled_config(base, 100.0).max_forward_speed == base.max_forward_speed * 5.0
    assert scaled_config(base, 0.0).max_forward_speed == pytest.approx(base.max_forward_speed * 0.1)


def test_to_bgr_accepts_chw_and_hwc_and_jpeg_roundtrip() -> None:
    import cv2

    chw = np.zeros((3, 4, 6), dtype=np.float32)
    chw[0] = 1.0  # red
    bgr = to_bgr(chw)
    assert bgr.shape == (4, 6, 3) and tuple(bgr[0, 0]) == (0, 0, 255)
    hwc = np.transpose(chw, (1, 2, 0))
    assert np.array_equal(to_bgr(hwc), bgr)
    decoded = cv2.imdecode(np.frombuffer(encode_jpeg(bgr, 95), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == bgr.shape and decoded[0, 0, 2] > 200


def test_load_then_step_drives_and_publishes_frames(tmp_path) -> None:
    session, renderer = _session(tmp_path, view="front_camera", end_policy="loop")
    assert session.state()["status"] == "created"
    session.load()
    state = session.state()
    assert state["status"] == "running" and state["scene_id"] == "fake_scene"
    assert state["views"] == list(SURROUND_CAMERAS) + ["cockpit", SURROUND_VIEW, "custom"]
    assert state["actor_ids"] == ["0", "1"] and state["frame_count"] == 18

    assert session.step_once(0.1) is True
    first = session.latest_frame
    assert first.frame_id == 1 and first.telemetry["speed_mps"] == 0.0 and first.telemetry["view"] == "front_camera"
    assert first.telemetry["cameras_rendered"] == ["front_camera"] and len(renderer.requests) == 1
    assert first.telemetry["image_width"] == WIDTH and first.telemetry["image_height"] == HEIGHT
    # the scene waits at its start until the first driving key: no clock, no new frames
    assert first.telemetry["status"] == "ready" and first.telemetry["scene_time"] == 0.0
    assert session.step_once(0.1) is False and session.state()["waiting_for_input"] is True

    session.set_keys(["w"])
    for _ in range(5):
        session.step_once(0.1)
    moving = session.latest_frame.telemetry
    assert moving["speed_mps"] == pytest.approx(5 * 0.5) and moving["throttle"] == 1.0 and moving["keys"] == ["w"]
    assert moving["position"][2] > 0.0 and moving["scene_time"] == pytest.approx(0.5)
    assert moving["frame_id"] == 6 and moving["status"] == "running" and session.state()["waiting_for_input"] is False
    session.set_keys([])
    session.step_once(0.1)     # releasing the keys does not stop the scene once it has started
    assert session.latest_frame.telemetry["status"] == "running" and session.latest_frame.telemetry["scene_time"] == pytest.approx(0.6)

    session.set_keys(["w", "d"])
    session.step_once(0.1)
    assert session.latest_frame.telemetry["yaw_deg"] > 0.0 and session.latest_frame.telemetry["steering"] == 1.0


def test_pause_renders_only_when_dirty_and_reset_restores(tmp_path) -> None:
    session, renderer = _session(tmp_path)
    session.load()
    session.set_keys(["w"])
    session.step_once(0.1)
    session.step_once(0.1)
    before = len(renderer.requests)
    session.set_paused(True)
    assert session.step_once(0.1) is True  # one re-render after the control change
    paused = session.latest_frame.telemetry
    assert paused["status"] == "paused" and paused["scene_time"] == pytest.approx(0.2)
    assert session.step_once(0.1) is False and len(renderer.requests) == before + 1
    session.set_view("back_camera")
    assert session.step_once(0.1) is True and session.latest_frame.telemetry["view"] == "back_camera"
    assert session.latest_frame.telemetry["scene_time"] == pytest.approx(0.2)

    session.set_paused(False)
    session.set_keys([])
    session.request_reset()
    session.step_once(0.1)
    reset = session.latest_frame.telemetry
    assert reset["scene_time"] == 0.0 and reset["speed_mps"] == 0.0 and reset["position"] == [0.0, 0.0, 0.0]
    # reset returns to the start AND waits for a key again
    assert reset["status"] == "ready" and session.step_once(0.1) is False
    session.set_keys(["w"])
    session.step_once(0.1)
    assert session.latest_frame.telemetry["status"] == "running" and session.latest_frame.telemetry["scene_time"] == pytest.approx(0.1)


def test_surround_view_composes_grid_and_view_validation(tmp_path) -> None:
    session, renderer = _session(tmp_path, view="surround")
    session.load()
    session.set_keys(["w"])
    session.step_once(0.1)
    telemetry = session.latest_frame.telemetry
    assert telemetry["cameras_rendered"] == list(SURROUND_CAMERAS)
    assert telemetry["image_width"] == 3 * WIDTH and telemetry["image_height"] == 2 * HEIGHT
    assert len(renderer.requests) == 6 and {request.timestamp for request in renderer.requests} == {0.1}
    with pytest.raises(ValueError):
        session.set_view("dashcam")
    session.apply({"view": "left_camera", "speed_scale": 2.0, "jpeg_quality": 50, "keys": ["s"]})
    session.step_once(0.1)
    telemetry = session.latest_frame.telemetry
    assert telemetry["view"] == "left_camera" and telemetry["jpeg_quality"] == 50 and telemetry["throttle"] == -1.0
    assert telemetry["max_speed_kph"] == pytest.approx(KinematicConfig().max_forward_speed * 2 * 3.6, abs=0.1)


def test_unknown_initial_view_falls_back_to_front_camera(tmp_path) -> None:
    session, _ = _session(tmp_path, view="nonexistent")
    session.load()
    assert session.state()["view"] == "front_camera"


def test_loop_thread_reports_loader_errors_and_closes(tmp_path) -> None:
    def failing_loader(path, device):
        raise FileNotFoundError(f"no asset at {path}")

    session = DriveSession(tmp_path / "missing", loader=failing_loader).start()
    assert session.wait_for_frame(0, timeout=5.0) is None
    state = session.state()
    assert state["status"] == "error" and "FileNotFoundError" in state["error"]
    session.close()
    assert session.state()["status"] == "closed" and session.closed


def test_loop_thread_streams_frames_until_closed(tmp_path) -> None:
    session, _ = _session(tmp_path, idle_sleep=0.001)
    session.start()
    frame = session.wait_for_frame(0, timeout=5.0)
    assert frame is not None and frame.jpeg[:2] == b"\xff\xd8"
    session.set_keys(["w"])
    later = session.wait_for_frame(frame.frame_id + 3, timeout=5.0)
    assert later is not None and later.telemetry["speed_mps"] > 0.0
    session.close()
    assert session.wait_for_frame(10**9, timeout=0.1) is None
    assert session.state()["status"] == "closed"


def test_control_change_during_render_is_not_lost(tmp_path) -> None:
    import threading

    session, renderer = _session(tmp_path)
    entered, release = threading.Event(), threading.Event()
    original = renderer.render

    def blocking_render(request):
        entered.set()
        release.wait(5.0)
        return original(request)

    renderer.render = blocking_render
    session.load()
    session.set_paused(True)
    worker = threading.Thread(target=session.step_once, args=(0.1,))
    worker.start()
    assert entered.wait(5.0)
    session.set_view("right_camera")   # arrives while the paused re-render is in flight
    release.set()
    worker.join(5.0)
    assert session.latest_frame.telemetry["view"] == "front_camera"
    renderer.render = original
    assert session.step_once(0.1) is True   # the newer control is still pending, so the view is re-rendered
    assert session.latest_frame.telemetry["view"] == "right_camera" and session.latest_frame.telemetry["status"] == "paused"
    assert session.step_once(0.1) is False


def test_close_waits_for_a_slow_loader_and_discards_its_result(tmp_path) -> None:
    import threading

    asset, renderer = _asset(), FakeRenderer()
    gate = threading.Event()
    calls = []

    def gated_loader(path, device):
        calls.append(path)
        gate.wait(5.0)
        return asset, renderer

    session = DriveSession(tmp_path / "slow" / "renderer_asset", loader=gated_loader).start()
    for _ in range(50):
        if calls:
            break
        __import__("time").sleep(0.01)
    closer = threading.Thread(target=session.close)
    closer.start()
    closer.join(0.3)
    assert closer.is_alive()                      # close() blocks while the loader is still running
    assert session.state()["status"] == "loading"
    gate.set()
    closer.join(5.0)
    assert not closer.is_alive()
    state = session.state()
    assert state["status"] == "closed" and session.asset is None and session.driver is None
    assert session.wait_for_frame(0, timeout=0.1) is None  # the late loader result was never attached


def test_partial_camera_asset_loads_without_surround(tmp_path) -> None:
    from splatpilot.runtime.rig import CameraRig

    cameras = ("front_left_camera", "front_camera", "front_right_camera")
    frames = []
    for index, name in enumerate(cameras):
        pose = np.eye(4)
        pose[0, 3] = index * 0.1
        frames.append(SimpleNamespace(camera_name=name, timestamp=0.0, world_from_camera=pose.tolist(),
                                      intrinsics=np.eye(4).tolist(), width=WIDTH, height=HEIGHT))
    rig = CameraRig(0.0, np.eye(4), {frame.camera_name: np.asarray(frame.world_from_camera) for frame in frames})
    asset = SimpleNamespace(frames=tuple(frames), camera_rig=rig, actor_ids=(), manifest=SimpleNamespace(dataset=SimpleNamespace(scene_id="three_cams")))
    renderer = FakeRenderer()
    session = DriveSession(tmp_path / "three_cams" / "renderer_asset", view="surround", loader=lambda p, d: (asset, renderer), clock=lambda: 0.0)
    assert session.load() is True
    state = session.state()
    assert state["views"] == list(cameras) + ["custom"] and state["view"] == "front_camera"
    with pytest.raises(ValueError):
        session.set_view("surround")
    with pytest.raises(ValueError):
        session.set_view("back_camera")
    session.set_view("front_right_camera")
    assert session.step_once(0.1) is True
    telemetry = session.latest_frame.telemetry
    assert telemetry["view"] == "front_right_camera" and telemetry["cameras_rendered"] == ["front_right_camera"]
    assert [request.camera_name for request in renderer.requests] == ["front_right_camera"]


def test_requested_initial_camera_is_kept_when_available(tmp_path) -> None:
    session, _ = _session(tmp_path, view="left_camera")
    session.load()
    assert session.state()["view"] == "left_camera"
    session, _ = _session(tmp_path, view="surround")
    session.load()
    assert session.state()["view"] == "surround"


def test_cockpit_view_renders_front_every_frame_and_strip_every_third(tmp_path) -> None:
    from splatpilot.web.session import COCKPIT_STRIP, COCKPIT_STRIP_EVERY, COCKPIT_VIEW

    session, renderer = _session(tmp_path, view=COCKPIT_VIEW)
    session.load()
    session.set_keys(["w"])
    assert COCKPIT_VIEW in session.state()["views"]
    rendered = []
    for _ in range(2 * COCKPIT_STRIP_EVERY + 1):
        session.step_once(0.1)
        rendered.append(tuple(session.latest_frame.telemetry["cameras_rendered"]))
    full = ("front_camera",) + COCKPIT_STRIP
    assert rendered[0] == full and rendered[COCKPIT_STRIP_EVERY] == full and rendered[2 * COCKPIT_STRIP_EVERY] == full
    assert all(frame == ("front_camera",) for index, frame in enumerate(rendered) if index % COCKPIT_STRIP_EVERY)
    telemetry = session.latest_frame.telemetry
    assert telemetry["view"] == COCKPIT_VIEW and telemetry["image_width"] == WIDTH
    strip_height = round(HEIGHT * (WIDTH // 5) / WIDTH)
    assert telemetry["image_height"] == HEIGHT + strip_height
    assert len(renderer.requests) == 3 * 6 + 4 * 1


def test_custom_view_uses_selected_cameras_and_reset_all_is_a_new_session(tmp_path) -> None:
    from splatpilot.web.session import COCKPIT_STRIP_EVERY, CUSTOM_VIEW

    # selection before loading: front is the main image, the two others form the strip (unknown names are dropped)
    session, renderer = _session(tmp_path, cameras=["left_camera", "front_camera", "back_camera", "dashcam"])
    session.load()
    session.set_keys(["w"])
    state = session.state()
    assert state["view"] == CUSTOM_VIEW and state["cameras"] == ["left_camera", "front_camera", "back_camera"]
    rendered = []
    for _ in range(COCKPIT_STRIP_EVERY + 1):
        session.step_once(0.1)
        rendered.append(tuple(session.latest_frame.telemetry["cameras_rendered"]))
    assert rendered[0] == ("front_camera", "left_camera", "back_camera")
    assert rendered[1] == ("front_camera",) and rendered[COCKPIT_STRIP_EVERY] == rendered[0]
    telemetry = session.latest_frame.telemetry
    assert telemetry["image_width"] == WIDTH and telemetry["image_height"] == HEIGHT + round(HEIGHT * (WIDTH // 2) / WIDTH)
    assert telemetry["cameras_selected"] == ["left_camera", "front_camera", "back_camera"]
    # a single selected camera is shown full size with no strip; without the front camera the first one is the main image
    session.apply({"cameras": ["right_camera"]})
    session.step_once(0.1)
    telemetry = session.latest_frame.telemetry
    assert telemetry["view"] == CUSTOM_VIEW and telemetry["cameras_rendered"] == ["right_camera"]
    assert telemetry["image_width"] == WIDTH and telemetry["image_height"] == HEIGHT
    session.apply({"cameras": ["back_camera", "left_camera"]})
    session.step_once(0.1)
    assert session.latest_frame.telemetry["cameras_rendered"] == ["back_camera", "left_camera"]
    with pytest.raises(ValueError):
        session.set_cameras([])
    with pytest.raises(ValueError):
        session.set_cameras(["dashcam"])
    # "Reset all" in the page unloads the session and loads a fresh one with a new selection
    session.close()
    fresh, _ = _session(tmp_path, cameras=["front_camera"])
    fresh.load()
    assert fresh.state()["cameras"] == ["front_camera"] and fresh.state()["view"] == CUSTOM_VIEW
    fresh.step_once(0.1)
    assert fresh.latest_frame.telemetry["cameras_rendered"] == ["front_camera"]
