import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")  # the web extra is optional; httpx (test extra) is required, so a missing one fails loudly
import httpx  # noqa: E402,F401
from fastapi.testclient import TestClient  # noqa: E402

from splatpilot.web.server import create_app, model_payload, pack_frame, unpack_frame  # noqa: E402
from splatpilot.web.session import StreamFrame  # noqa: E402


def _receive_frame(socket):
    """Receive one binary frame message and return (header, jpeg)."""
    return unpack_frame(socket.receive_bytes())


def _manifest(scene_id: str) -> dict:
    return {
        "format": "autonomous_world_renderer", "format_version": 1,
        "backend": {"name": "hugsim_emd", "version": 1},
        "dataset": {"name": "kitscenes", "scene_id": scene_id},
        "training": {"ground_iteration": 30000, "world_iteration": 30000},
        "ego_layer": {"type": "pca", "path": "ego/pca"},
        "dynamic_actors": {"actor_ids": ["0"]},
    }


class FakeSession:
    instances = []
    start_gate = None   # threading.Event: when set on the class, start() blocks until it is set
    on_wait = None      # callable(session) invoked inside wait_for_frame before a frame is returned

    def __init__(self, asset_path, **kwargs) -> None:
        self.asset_path = Path(asset_path)
        self.kwargs = kwargs
        self.started = False
        self.closed = False
        self.controls = []
        self.keys = ()
        self._frame_id = 0
        FakeSession.instances.append(self)

    def start(self):
        if FakeSession.start_gate is not None:
            FakeSession.start_gate.wait(5.0)
        self.started = True
        return self

    def close(self) -> None:
        self.closed = True

    def apply(self, control) -> None:
        if control.get("view") == "bad":
            raise ValueError("unknown view 'bad'")
        self.controls.append(dict(control))
        if control.get("keys") is not None:
            self.keys = tuple(control["keys"])

    def set_keys(self, keys) -> None:
        self.keys = tuple(sorted(keys))

    def state(self) -> dict:
        return {"status": "running", "scene_id": self.asset_path.parent.name, "keys": list(self.keys), "closed": self.closed}

    def wait_for_frame(self, after_id, timeout=None):
        hook, FakeSession.on_wait = FakeSession.on_wait, None
        if hook is not None:
            hook(self)
        if self._frame_id >= 3:
            return None
        self._frame_id += 1
        return StreamFrame(self._frame_id, b"\xff\xd8fake", {"frame_id": self._frame_id, "render_fps": 12.5, "scene": self.asset_path.parent.name})


@pytest.fixture
def client(tmp_path):
    root = tmp_path / "RENDERER_BUILDS"
    for scene in ("scene_one_f000_049", "scene_two_f000_049"):
        asset = root / "kitscenes" / scene / "renderer_asset"
        asset.mkdir(parents=True)
        (asset / "manifest.json").write_text(json.dumps(_manifest(scene)), encoding="utf-8")
    FakeSession.instances.clear()
    FakeSession.start_gate = None
    FakeSession.on_wait = None
    app = create_app([root], device="cpu", session_factory=FakeSession, jpeg_quality=70)
    with TestClient(app) as test_client:
        yield test_client


def test_index_and_scene_listing(client) -> None:
    page = client.get("/")
    assert page.status_code == 200 and "SplatPilot" in page.text and "/static/app.js" in page.text
    assert client.get("/static/app.js").status_code == 200
    scenes = client.get("/api/scenes").json()
    assert [scene["id"] for scene in scenes["scenes"]] == ["scene_one_f000_049", "scene_two_f000_049"]
    assert scenes["problems"] == [] and len(scenes["roots"]) == 1
    assert client.get("/api/session").json() == {"generation": 0, "session": None}


def test_load_control_reload_and_unload(client) -> None:
    assert client.post("/api/scenes/nope/load").status_code == 404
    assert client.post("/api/scenes/scene_one_f000_049/load", json={"end_policy": "sideways"}).status_code == 400
    assert client.post("/api/session/control", json={"keys": ["w"]}).status_code == 409

    loaded = client.post("/api/scenes/scene_one_f000_049/load", json={"end_policy": "stop", "view": "surround"}).json()
    first = FakeSession.instances[-1]
    assert loaded["session"]["scene_id"] == "scene_one_f000_049" and first.started
    assert first.kwargs == {"device": "cpu", "end_policy": "stop", "view": "surround", "jpeg_quality": 70}
    assert first.asset_path.name == "renderer_asset"

    controlled = client.post("/api/session/control", json={"keys": ["w", "d"], "speed_scale": 2.0, "reset": True}).json()
    assert controlled["session"]["keys"] == ["d", "w"] and controlled["generation"] == 1
    assert first.controls[-1] == {"speed_scale": 2.0, "reset": True} and first.keys == ("d", "w")
    assert client.post("/api/session/control", json={"speed_scale": 99}).status_code == 422
    assert client.post("/api/session/control", json={"view": "bad"}).status_code == 400

    client.post("/api/scenes/scene_two_f000_049/load")
    second = FakeSession.instances[-1]
    assert first.closed and second is not first and not second.closed
    assert client.get("/api/session").json()["session"]["scene_id"] == "scene_two_f000_049"

    assert client.post("/api/session/unload").json() == {"generation": 3, "session": None}
    assert second.closed

    # the camera selection made before driving reaches the session; an empty selection is rejected
    assert client.post("/api/scenes/scene_one_f000_049/load", json={"cameras": []}).status_code == 400
    picked = client.post("/api/scenes/scene_one_f000_049/load", json={"cameras": ["front_camera", "back_camera"]}).json()
    assert picked["session"]["scene_id"] == "scene_one_f000_049"
    assert FakeSession.instances[-1].kwargs["cameras"] == ["front_camera", "back_camera"]
    assert client.post("/api/session/control", json={"cameras": ["left_camera"]}).status_code == 200
    assert FakeSession.instances[-1].controls[-1] == {"cameras": ["left_camera"], "reset": False}
    client.post("/api/session/unload")


def test_websocket_streams_frames_and_clears_keys_on_disconnect(client) -> None:
    with client.websocket_connect("/ws") as socket:
        assert socket.receive_json() == {"type": "state", "generation": 0, "session": None}
    client.post("/api/scenes/scene_one_f000_049/load")
    session = FakeSession.instances[-1]
    with client.websocket_connect("/ws") as socket:
        rebind = socket.receive_json()
        assert rebind["type"] == "state" and rebind["generation"] == 1 and rebind["session"]["scene_id"] == "scene_one_f000_049"
        header, jpeg = _receive_frame(socket)
        assert header["type"] == "frame" and header["generation"] == 1 and header["telemetry"]["frame_id"] == 1
        assert jpeg == b"\xff\xd8fake"
        socket.send_text(json.dumps({"keys": ["a"], "paused": True}))
        socket.send_text("not json")
        socket.send_text(json.dumps({"view": "bad"}))
        messages = []
        for _ in range(12):
            message = socket.receive()
            messages.append(message)
            if "text" in message and json.loads(message["text"]).get("type") == "error":
                break
        texts = [json.loads(m["text"]) for m in messages if "text" in m]
        frames = [unpack_frame(m["bytes"])[0] for m in messages if "bytes" in m]
        assert any(m.get("type") == "error" and "bad" in m["message"] for m in texts)
        assert frames and all(f["type"] == "frame" and f["generation"] == 1 for f in frames)
        assert any(m.get("type") == "state" for m in texts)
        assert session.controls[0] == {"paused": True} and session.keys == ("a",)
    assert session.keys == ()


def test_passive_socket_disconnect_keeps_other_sockets_keys(client) -> None:
    client.post("/api/scenes/scene_one_f000_049/load")
    session = FakeSession.instances[-1]
    with client.websocket_connect("/ws") as driver:
        driver.receive_json()
        driver.send_text(json.dumps({"keys": ["w"]}))
        for _ in range(6):
            if session.keys == ("w",):
                break
            driver.receive()
        assert session.keys == ("w",)
        with client.websocket_connect("/ws") as passive:
            passive.receive_json()
            passive.send_text(json.dumps({"keys": ["a"]}))
            for _ in range(6):
                if session.keys == ("a", "w"):
                    break
                passive.receive()
            assert session.keys == ("a", "w")  # union of both connections
        for _ in range(6):
            if session.keys == ("w",):
                break
            driver.receive()
        assert session.keys == ("w",)  # the passive socket released only its own keys
    assert session.keys == ()


def test_replacement_drops_stale_frames_controls_and_keys(client) -> None:
    client.post("/api/scenes/scene_one_f000_049/load")
    first = FakeSession.instances[-1]
    manager = client.app.state.manager
    with client.websocket_connect("/ws") as socket:
        header = socket.receive_json()
        assert header["type"] == "state" and header["generation"] == 1
        socket.send_text(json.dumps({"keys": ["w"]}))
        for _ in range(8):
            if first.keys == ("w",):
                break
            socket.receive()
        assert first.keys == ("w",)
        # replace the scene from inside the wait: the frame the old session returns must never reach the socket
        FakeSession.on_wait = lambda session: manager.load("scene_two_f000_049")
        received = []
        for _ in range(10):
            message = socket.receive()
            payload = json.loads(message["text"]) if "text" in message else unpack_frame(message["bytes"])[0]
            received.append(payload)
            if payload.get("type") == "frame" and payload["generation"] == 2:
                break
        second = FakeSession.instances[-1]
        assert first.closed and second is not first and manager.generation == 2
        rebind = next(i for i, m in enumerate(received) if m.get("type") == "state" and m["generation"] == 2)
        before = [m for m in received[:rebind] if m.get("type") == "frame"]
        after = [m for m in received[rebind:] if m.get("type") == "frame"]
        assert all(m["generation"] == 1 and m["telemetry"]["scene"] == "scene_one_f000_049" for m in before)
        assert after and all(m["generation"] == 2 and m["telemetry"]["scene"] == "scene_two_f000_049" for m in after)
        assert after[0]["telemetry"]["frame_id"] == 1  # frame ids restart with the new session; no scene_one frame after the rebind
        assert second.keys == ()  # keys are forgotten on replacement until the page re-sends them
        assert manager.apply_control({"keys": ["s"]}, connection="late", generation=1) is False
        assert second.keys == ()


def test_manager_serializes_concurrent_loads_and_unload(tmp_path) -> None:
    import threading

    from splatpilot.web.server import SessionManager

    root = tmp_path / "RENDERER_BUILDS"
    for scene in ("scene_one_f000_049", "scene_two_f000_049"):
        asset = root / "kitscenes" / scene / "renderer_asset"
        asset.mkdir(parents=True)
        (asset / "manifest.json").write_text(json.dumps(_manifest(scene)), encoding="utf-8")
    FakeSession.instances.clear()
    FakeSession.start_gate = threading.Event()
    manager = SessionManager([root], device="cpu", session_factory=FakeSession)
    errors = []

    def run(action):
        try:
            action()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=run, args=(lambda: manager.load("scene_one_f000_049"),)),
        threading.Thread(target=run, args=(lambda: manager.load("scene_two_f000_049"),)),
        threading.Thread(target=run, args=(manager.unload,)),
    ]
    for thread in threads:
        thread.start()
    FakeSession.start_gate.set()
    for thread in threads:
        thread.join(10.0)
    FakeSession.start_gate = None
    assert errors == []
    live = [session for session in FakeSession.instances if not session.closed]
    assert len(live) <= 1 and all(session.started for session in FakeSession.instances)
    resident = manager.session
    assert (resident is None and live == []) or (resident is live[0])
    assert manager.generation == 3
    assert sum(1 for session in FakeSession.instances if session.closed) == len(FakeSession.instances) - len(live)


def test_frame_packing_roundtrip_and_model_payload_compatibility() -> None:
    message = pack_frame(7, {"frame_id": 3, "view": "front_camera"}, b"\xff\xd8\x00jpeg")
    header, jpeg = unpack_frame(message)
    assert header == {"type": "frame", "generation": 7, "telemetry": {"frame_id": 3, "view": "front_camera"}}
    assert jpeg == b"\xff\xd8\x00jpeg" and message[:4] == len(json.dumps(header).encode()).to_bytes(4, "big")

    class V1Model:
        def dict(self, exclude_none=True):
            return {"keys": ["w"], "paused": None} if not exclude_none else {"keys": ["w"]}

    class V2Model(V1Model):
        def model_dump(self, exclude_none=True):
            return {"keys": ["s"]}

    assert model_payload(V1Model()) == {"keys": ["w"]}
    assert model_payload(V2Model()) == {"keys": ["s"]}


def test_replacement_waits_for_a_slow_real_session_to_close(tmp_path) -> None:
    import functools
    import threading
    import time
    from types import SimpleNamespace

    import numpy as np

    from splatpilot.interactive.driver import SURROUND_CAMERAS
    from splatpilot.runtime.rig import CameraRig
    from splatpilot.web.server import SessionManager
    from splatpilot.web.session import DriveSession

    root = tmp_path / "RENDERER_BUILDS"
    for scene in ("scene_one_f000_049", "scene_two_f000_049"):
        asset = root / "kitscenes" / scene / "renderer_asset"
        asset.mkdir(parents=True)
        (asset / "manifest.json").write_text(json.dumps(_manifest(scene)), encoding="utf-8")
    frames = []
    for index, name in enumerate(SURROUND_CAMERAS):
        pose = np.eye(4)
        pose[0, 3] = index * 0.1
        frames.append(SimpleNamespace(camera_name=name, timestamp=0.0, world_from_camera=pose.tolist(), intrinsics=np.eye(4).tolist(), width=8, height=4))
    rig = CameraRig(0.0, np.eye(4), {f.camera_name: np.asarray(f.world_from_camera) for f in frames})

    class Renderer:
        def render(self, request):
            return SimpleNamespace(rgb=np.zeros((3, request.height, request.width), dtype=np.float32))

    gate = threading.Event()
    active, peak, lock = [0], [0], threading.Lock()

    def loader(path, device):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        try:
            if path.parent.name == "scene_one_f000_049":
                gate.wait(5.0)
            return SimpleNamespace(frames=tuple(frames), camera_rig=rig, actor_ids=(), manifest=SimpleNamespace(dataset=SimpleNamespace(scene_id=path.parent.name))), Renderer()
        finally:
            with lock:
                active[0] -= 1

    manager = SessionManager([root], device="cpu", session_factory=functools.partial(DriveSession, loader=loader, idle_sleep=0.001))
    manager.load("scene_one_f000_049")
    first = manager.session
    replacement = threading.Thread(target=manager.load, args=("scene_two_f000_049",))
    replacement.start()
    time.sleep(0.3)
    assert replacement.is_alive() and manager.session is None   # waiting for the slow first session to close
    assert peak[0] == 1
    gate.set()
    replacement.join(10.0)
    assert not replacement.is_alive()
    second = manager.session
    assert second is not None and second is not first and second.scene_id == "scene_two_f000_049"
    assert first.state()["status"] == "closed" and first.asset is None
    assert peak[0] == 1                                            # loaders never overlapped
    assert second.wait_for_frame(0, timeout=5.0) is not None
    manager.unload()
