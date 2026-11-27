"""One loaded scene driven from the browser.

``DriveSession`` owns the renderer asset, the ``WorldRenderer`` and an ``InteractiveDriver``
on a dedicated thread: it loads the asset once, then runs a simulation/render loop that
turns the currently pressed keys into ``ControlCommand``s, advances the ego kinematics and
the scene clock, renders the selected camera(s), JPEG-encodes the view and publishes it
with telemetry for the WebSocket.  Nothing here touches Gaussian state: driving only
changes ``world_from_ego`` and ``scene_time`` of ordinary ``RenderRequest``s.
"""

from __future__ import annotations

import gc
import math
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np

from splatpilot.interactive.controls import ControlCommand
from splatpilot.interactive.driver import InteractiveDriver, SURROUND_CAMERAS
from splatpilot.interactive.kinematics import KinematicConfig
from splatpilot.runtime.video import compose_camera_grid

SURROUND_VIEW = "surround"
COCKPIT_VIEW = "cockpit"                      # front camera full size, the other five as a strip below
COCKPIT_STRIP = ("front_left_camera", "left_camera", "back_camera", "right_camera", "front_right_camera")
COCKPIT_STRIP_EVERY = 3                       # the strip is re-rendered every N frames (one render per frame otherwise)
CUSTOM_VIEW = "custom"                        # the cameras the driver ticked before loading: main camera + strip of the rest
VALID_KEYS = frozenset("wasd")
_KEY_THROTTLE = {"w": 1.0, "s": -1.0}
_KEY_STEERING = {"a": -1.0, "d": 1.0}
MIN_SPEED_SCALE, MAX_SPEED_SCALE = 0.1, 5.0
MIN_QUALITY, MAX_QUALITY = 30, 100
MAX_STEP_SECONDS = 0.25


def command_from_keys(keys: Iterable[str]) -> ControlCommand:
    """W/S throttle, A/D steering; opposite keys cancel, unknown keys are ignored."""
    pressed = {str(key).lower() for key in keys} & VALID_KEYS
    throttle = sum(_KEY_THROTTLE.get(key, 0.0) for key in pressed)
    steering = sum(_KEY_STEERING.get(key, 0.0) for key in pressed)
    return ControlCommand(throttle=max(-1.0, min(1.0, throttle)), steering=max(-1.0, min(1.0, steering)))


def scaled_config(base: KinematicConfig, scale: float) -> KinematicConfig:
    """Scale top speed and acceleration together so the time to reach top speed is unchanged."""
    factor = max(MIN_SPEED_SCALE, min(MAX_SPEED_SCALE, float(scale)))
    return replace(
        base,
        acceleration=base.acceleration * factor,
        max_forward_speed=base.max_forward_speed * factor,
        max_reverse_speed=base.max_reverse_speed * factor,
    )


def to_bgr(rgb) -> np.ndarray:
    """Accept a CHW float tensor/array in [0, 1] (the renderer output) or an HWC array."""
    import cv2

    if hasattr(rgb, "detach"):
        array = rgb.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    else:
        array = np.asarray(rgb, dtype=np.float32)
        if array.ndim == 3 and array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
            array = np.transpose(array, (1, 2, 0))
        array = np.clip(array, 0.0, 1.0)
    return cv2.cvtColor((array * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def compose_cockpit(front: np.ndarray, strip: Mapping[str, np.ndarray], order: Iterable[str]) -> np.ndarray:
    """Front image full size with the strip cameras side by side below it (each 1/len(order) of the width, labelled)."""
    import cv2

    names = tuple(order)
    width = int(front.shape[1])
    cell_width = max(width // len(names), 2)
    cells = []
    for name in names:
        image = strip.get(name)
        if image is None:
            cells.append(None)
            continue
        cell_height = max(int(round(image.shape[0] * cell_width / image.shape[1])), 2)
        cells.append(cv2.resize(image, (cell_width, cell_height), interpolation=cv2.INTER_AREA))
    cell_height = max((cell.shape[0] for cell in cells if cell is not None), default=max(front.shape[0] // 5, 2))
    row = []
    for name, cell in zip(names, cells):
        if cell is None:
            cell = np.zeros((cell_height, cell_width, 3), dtype=np.uint8)
        elif cell.shape[0] != cell_height:
            cell = cv2.resize(cell, (cell_width, cell_height), interpolation=cv2.INTER_AREA)
        cell = cell.copy()
        cv2.putText(cell, name.replace("_camera", ""), (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        row.append(cell)
    strip_row = np.hstack(row)
    if strip_row.shape[1] != width:
        strip_row = cv2.resize(strip_row, (width, cell_height), interpolation=cv2.INTER_AREA)
    return np.vstack([front, strip_row])


def encode_jpeg(bgr: np.ndarray, quality: int) -> bytes:
    import cv2

    ok, buffer = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buffer.tobytes()


def _default_loader(asset_path: Path, device: str):
    from splatpilot.assets import RendererAsset
    from splatpilot.runtime import WorldRenderer

    asset = RendererAsset.load(asset_path)
    return asset, WorldRenderer.from_asset(asset, device=device)


def _release_cuda_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - best effort
        pass


def _gpu_memory_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.memory_allocated() / 1048576.0, 1)
    except Exception:  # noqa: BLE001 - telemetry only
        return None
    return None


@dataclass(frozen=True)
class StreamFrame:
    frame_id: int
    jpeg: bytes
    telemetry: Mapping[str, object]


class DriveSession:
    """Scene loading, control state and the render loop for one browser-driven scene."""

    def __init__(
        self,
        asset_path: str | Path,
        *,
        device: str = "cuda",
        end_policy: str = "loop",
        view: str = "front_camera",
        jpeg_quality: int = 85,
        speed_scale: float = 1.0,
        cameras: Iterable[str] | None = None,
        loader: Callable[[Path, str], tuple[object, object]] | None = None,
        clock: Callable[[], float] = time.perf_counter,
        idle_sleep: float = 0.02,
    ) -> None:
        self.asset_path = Path(asset_path).expanduser().resolve()
        self.device = device
        self.end_policy = end_policy
        self._loader = loader or _default_loader
        self._clock = clock
        self._idle_sleep = float(idle_sleep)
        self._lock = threading.Lock()
        self._frame_ready = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.status = "created"
        self.error: str | None = None
        self.scene_id = self.asset_path.parent.name
        self.asset = None
        self.renderer = None
        self.driver: InteractiveDriver | None = None
        self._base_config = KinematicConfig()
        self._keys: frozenset[str] = frozenset()
        self._paused = False
        self._armed = True              # the scene stays still until the first driving key; reset re-arms it
        self._reset_requested = False
        # Every control that must be re-rendered even while paused bumps _control_revision; a step
        # records the revision it rendered, so a change made while a render was in flight is never lost.
        self._control_revision = 1
        self._rendered_revision = 0
        self._view = str(view)
        self._strip_cache: dict[str, np.ndarray] = {}
        self._strip_age = 0
        selected = tuple(dict.fromkeys(str(name) for name in (cameras or ())))
        self._custom_cameras: tuple[str, ...] = selected or ("front_camera",)
        if selected:
            self._view = CUSTOM_VIEW
        self._quality = self._clamp_quality(jpeg_quality)
        self._speed_scale = max(MIN_SPEED_SCALE, min(MAX_SPEED_SCALE, float(speed_scale)))
        self._frame: StreamFrame | None = None
        self._frame_id = 0
        self._last_step_time: float | None = None
        self._loop_fps = 0.0
        self._loaded_seconds: float | None = None

    # ----------------------------------------------------------------- lifecycle
    def start(self) -> "DriveSession":
        if self._thread is not None:
            raise RuntimeError("session already started")
        self._thread = threading.Thread(target=self._run, name=f"drive-{self.scene_id}", daemon=True)
        self._thread.start()
        return self

    @staticmethod
    def _initial_camera(asset, requested: str) -> str:
        """A packaged camera to build the driver on: the requested one, else front_camera, else the first available."""
        rig_cameras = set(asset.camera_rig.ego_from_camera) if hasattr(asset, "camera_rig") else set()
        available = sorted({frame.camera_name for frame in asset.frames} & rig_cameras)
        if not available:
            raise ValueError("asset has no packaged camera that is also in its camera rig")
        if requested in available:
            return requested
        return "front_camera" if "front_camera" in available else available[0]

    def load(self) -> bool:
        """Load asset and renderer on the calling thread (the loop thread in normal use).

        Returns False when the session was closed while loading: the loaded models are then released
        instead of attached, so a replacement never inherits a late loader result.
        """
        started = time.perf_counter()
        with self._lock:
            self.status = "loading"
        asset, renderer = self._loader(self.asset_path, self.device)
        if self._stop.is_set():
            del asset, renderer
            _release_cuda_memory()
            return False
        # The driver is built on one camera that the asset really has; views (incl. surround, only when all six
        # cameras exist) are derived from driver.available_cameras, so partial-camera assets still load.
        camera = self._initial_camera(asset, self._view)
        driver = InteractiveDriver(asset, renderer, view="front", camera_name=camera, end_policy=self.end_policy)
        driver.kinematics.config = scaled_config(self._base_config, self._speed_scale)
        with self._lock:
            self.asset, self.renderer, self.driver = asset, renderer, driver
            self.scene_id = getattr(getattr(getattr(asset, "manifest", None), "dataset", None), "scene_id", self.scene_id)
            available = driver.available_cameras
            valid = tuple(name for name in self._custom_cameras if name in available)
            self._custom_cameras = valid or (camera,)
            if self._view not in self.available_views():
                self._view = camera
            self._loaded_seconds = time.perf_counter() - started
            self.status = "running"
            self._control_revision += 1
        return True

    def _run(self) -> None:
        try:
            if not self.load():
                return
        except Exception as exc:  # noqa: BLE001 - reported to the browser
            with self._frame_ready:
                self.status = "error"
                self.error = f"{type(exc).__name__}: {exc}"
                self._frame_ready.notify_all()
            return
        while not self._stop.is_set():
            try:
                produced = self.step_once()
            except Exception as exc:  # noqa: BLE001 - reported to the browser
                with self._frame_ready:
                    self.status = "error"
                    self.error = f"{type(exc).__name__}: {exc}"
                    self._frame_ready.notify_all()
                return
            if not produced:
                time.sleep(self._idle_sleep)

    def close(self) -> None:
        """Stop the loop and release the models; returns only when the worker thread has exited.

        Waiting without a timeout is deliberate: the one-resident-scene contract means a replacement
        must not start a second renderer while this one is still loading or rendering.
        """
        self._stop.set()
        with self._frame_ready:
            self._frame_ready.notify_all()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join()
        with self._lock:
            self.status = "closed"
            self.driver = None
            self.renderer = None
            self.asset = None
        _release_cuda_memory()

    @property
    def closed(self) -> bool:
        return self._stop.is_set()

    # ------------------------------------------------------------------ controls
    @staticmethod
    def _clamp_quality(value: int) -> int:
        return max(MIN_QUALITY, min(MAX_QUALITY, int(value)))

    def set_keys(self, keys: Iterable[str]) -> None:
        pressed = frozenset(str(key).lower() for key in keys) & VALID_KEYS
        with self._lock:
            self._keys = pressed

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = bool(paused)
            self._control_revision += 1

    def request_reset(self) -> None:
        with self._lock:
            self._reset_requested = True
            self._control_revision += 1

    def set_speed_scale(self, scale: float) -> None:
        with self._lock:
            self._speed_scale = max(MIN_SPEED_SCALE, min(MAX_SPEED_SCALE, float(scale)))
            if self.driver is not None:
                self.driver.kinematics.config = scaled_config(self._base_config, self._speed_scale)

    def set_view(self, view: str) -> None:
        name = str(view)
        with self._lock:
            if name not in self.available_views():
                raise ValueError(f"unknown view {name!r}; available: {self.available_views()}")
            self._view = name
            self._control_revision += 1

    def set_quality(self, quality: int) -> None:
        with self._lock:
            self._quality = self._clamp_quality(quality)

    def apply(self, control: Mapping[str, object]) -> None:
        """Apply a browser control message: keys, paused, reset, speed_scale, view, jpeg_quality."""
        if control.get("keys") is not None:
            self.set_keys(control["keys"])  # type: ignore[arg-type]
        if control.get("paused") is not None:
            self.set_paused(bool(control["paused"]))
        if control.get("reset"):
            self.request_reset()
        if control.get("speed_scale") is not None:
            self.set_speed_scale(float(control["speed_scale"]))  # type: ignore[arg-type]
        if control.get("cameras") is not None:
            self.set_cameras(list(control["cameras"]))  # type: ignore[arg-type]
        if control.get("view") is not None:
            self.set_view(str(control["view"]))
        if control.get("jpeg_quality") is not None:
            self.set_quality(int(control["jpeg_quality"]))  # type: ignore[arg-type]

    def available_views(self) -> tuple[str, ...]:
        driver = self.driver
        if driver is None:
            return (self._view,)
        cameras = driver.available_cameras
        views = [name for name in SURROUND_CAMERAS if name in cameras]
        views.extend(name for name in cameras if name not in views)
        if all(name in cameras for name in SURROUND_CAMERAS):
            views.append(COCKPIT_VIEW)
            views.append(SURROUND_VIEW)
        views.append(CUSTOM_VIEW)
        return tuple(views)

    def set_cameras(self, cameras: Iterable[str]) -> None:
        """Select the cameras of the custom view (front, or the first one, is the main image; the rest form the strip)."""
        selected = tuple(dict.fromkeys(str(name) for name in cameras))
        if not selected:
            raise ValueError("select at least one camera")
        with self._lock:
            driver = self.driver
            if driver is not None:
                unknown = [name for name in selected if name not in driver.available_cameras]
                if unknown:
                    raise ValueError(f"unknown cameras {unknown}; available: {list(driver.available_cameras)}")
            self._custom_cameras = selected
            self._view = CUSTOM_VIEW
            self._strip_cache = {}       # a new selection renders its strip fresh on the next frame
            self._control_revision += 1

    def _custom_layout(self) -> tuple[str, tuple[str, ...]]:
        selected = self._custom_cameras
        main = "front_camera" if "front_camera" in selected else selected[0]
        strip = tuple(name for name in COCKPIT_STRIP if name in selected and name != main)
        strip += tuple(name for name in selected if name not in COCKPIT_STRIP and name != main)
        return main, strip

    # ---------------------------------------------------------------- simulation
    def _camera_names(self, view: str) -> tuple[str, ...]:
        if view == SURROUND_VIEW:
            return SURROUND_CAMERAS
        if view in (COCKPIT_VIEW, CUSTOM_VIEW):
            main, strip = self._layout(view)
            if not strip:
                return (main,)
            # the main camera every frame; the strip cameras only when the cache is missing one of them or is stale
            stale = any(name not in self._strip_cache for name in strip) or self._strip_age + 1 >= COCKPIT_STRIP_EVERY
            return (main,) + (strip if stale else ())
        return (view,)

    def _layout(self, view: str) -> tuple[str, tuple[str, ...]]:
        return ("front_camera", COCKPIT_STRIP) if view == COCKPIT_VIEW else self._custom_layout()

    def _compose_with_strip(self, images: dict[str, np.ndarray], view: str) -> np.ndarray:
        main, strip = self._layout(view)
        if not strip:
            return images[main]
        if all(name in images for name in strip):
            self._strip_cache = {name: images[name] for name in strip}
            self._strip_age = 0
        else:
            self._strip_age += 1
        return compose_cockpit(images[main], self._strip_cache, strip)

    def step_once(self, dt: float | None = None) -> bool:
        """Advance one simulation step and publish a frame; returns False when nothing had to be rendered."""
        driver = self.driver
        if driver is None:
            return False
        now = self._clock()
        with self._lock:
            keys, paused, reset, view, quality = self._keys, self._paused, self._reset_requested, self._view, self._quality
            revision = self._control_revision
            dirty = revision != self._rendered_revision
            self._reset_requested = False
            if reset:
                self._armed = True
            elif keys:
                self._armed = False     # the first driving key starts the scene clock
            armed = self._armed
        if dt is None:
            dt = 0.0 if self._last_step_time is None else now - self._last_step_time
        dt = max(0.0, min(float(dt), MAX_STEP_SECONDS))
        if reset:
            driver.reset()
            command = ControlCommand(reset=True)
        elif paused or armed:
            # paused, or waiting at the start for the first driving key: re-render only after a control change
            if not dirty:
                self._last_step_time = now
                return False
            command = ControlCommand()
        else:
            command = command_from_keys(keys)
            driver.kinematics.update(command, dt)
            driver.clock.advance(dt)
        names = self._camera_names(view)
        frame = driver.render_world_state(driver.world_state, state=driver.kinematics.state, camera_names=names)
        encode_started = time.perf_counter()
        images = {name: to_bgr(result.rgb) for name, result in frame.results.items()}
        if view == SURROUND_VIEW:
            image = compose_camera_grid(images, SURROUND_CAMERAS, columns=3)
        elif view in (COCKPIT_VIEW, CUSTOM_VIEW):
            image = self._compose_with_strip(images, view)
        else:
            image = images[view]
        jpeg = encode_jpeg(image, quality)
        encode_seconds = time.perf_counter() - encode_started
        if self._last_step_time is not None and now > self._last_step_time:
            instant = 1.0 / (now - self._last_step_time)
            self._loop_fps = instant if self._loop_fps == 0.0 else 0.8 * self._loop_fps + 0.2 * instant
        self._last_step_time = now
        position = np.asarray(frame.world_state.world_from_ego, dtype=np.float64)[:3, 3]
        telemetry = {
            "status": "paused" if paused else ("ready" if armed else ("stopped" if driver.clock.stopped else "running")),
            "view": view,
            "image_width": int(image.shape[1]),
            "image_height": int(image.shape[0]),
            "render_fps": round(float(frame.render_fps), 2),
            "render_ms": round(float(frame.render_seconds) * 1000.0, 1),
            "encode_ms": round(encode_seconds * 1000.0, 1),
            "loop_fps": round(self._loop_fps, 2),
            "speed_mps": round(float(frame.state.speed), 3),
            "speed_kph": round(float(frame.state.speed) * 3.6, 1),
            "yaw_deg": round(math.degrees(float(frame.state.yaw)), 2),
            "position": [round(float(value), 3) for value in position],
            "scene_time": round(float(frame.world_state.scene_time), 3),
            "scene_time_range": [float(driver.clock.minimum_time), float(driver.clock.maximum_time)],
            "clock_stopped": bool(driver.clock.stopped),
            "throttle": float(command.throttle),
            "steering": float(command.steering),
            "keys": sorted(keys),
            "speed_scale": self._speed_scale,
            "max_speed_kph": round(driver.kinematics.config.max_forward_speed * 3.6, 1),
            "jpeg_quality": quality,
            "jpeg_bytes": len(jpeg),
            "cameras_rendered": list(names),
            "cameras_selected": list(self._custom_cameras),
            "gpu_memory_mb": _gpu_memory_mb(),
        }
        with self._frame_ready:
            self._frame_id += 1
            telemetry["frame_id"] = self._frame_id
            self._frame = StreamFrame(self._frame_id, jpeg, telemetry)
            self._rendered_revision = revision  # newer controls keep the session dirty
            self._frame_ready.notify_all()
        return True

    # ------------------------------------------------------------------- outputs
    def wait_for_frame(self, after_id: int, timeout: float | None = None) -> StreamFrame | None:
        """Block until a frame newer than ``after_id`` exists (or the session stops / times out)."""
        with self._frame_ready:
            self._frame_ready.wait_for(
                lambda: self._stop.is_set() or self.status == "error" or self._frame_id > int(after_id), timeout,
            )
            frame = self._frame
            return frame if frame is not None and frame.frame_id > int(after_id) else None

    @property
    def latest_frame(self) -> StreamFrame | None:
        with self._lock:
            return self._frame

    def state(self) -> dict[str, object]:
        with self._lock:
            driver = self.driver
            frame = self._frame
            return {
                "status": self.status,
                "error": self.error,
                "scene_id": self.scene_id,
                "asset_path": str(self.asset_path),
                "device": self.device,
                "end_policy": self.end_policy,
                "view": self._view,
                "views": list(self.available_views()),
                "cameras": list(self._custom_cameras),
                "paused": self._paused,
                "waiting_for_input": self._armed,
                "keys": sorted(self._keys),
                "speed_scale": self._speed_scale,
                "jpeg_quality": self._quality,
                "actor_ids": list(getattr(self.asset, "actor_ids", ())) if self.asset is not None else [],
                "frame_count": len(getattr(self.asset, "frames", ())) if self.asset is not None else 0,
                "load_seconds": None if self._loaded_seconds is None else round(self._loaded_seconds, 2),
                "scene_time_range": (
                    [float(driver.clock.minimum_time), float(driver.clock.maximum_time)] if driver is not None else None
                ),
                "frame_id": self._frame_id,
                "telemetry": dict(frame.telemetry) if frame is not None else None,
            }
