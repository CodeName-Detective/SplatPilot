from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Mapping

from splatpilot.core.types import RenderRequest
from splatpilot.runtime import EndOfSequencePolicy, SceneClock, WorldState

from .controls import ControlCommand
from .kinematics import EgoKinematics, EgoState, KinematicConfig


SURROUND_CAMERAS = (
    "front_left_camera", "front_camera", "front_right_camera",
    "left_camera", "back_camera", "right_camera",
)


@dataclass(frozen=True)
class DriveFrame:
    results: Mapping[str, object]
    state: EgoState
    world_state: WorldState
    world_from_cameras: Mapping[str, object]
    render_fps: float
    render_seconds: float

    @property
    def result(self):
        return self.results["front_camera"] if "front_camera" in self.results else next(iter(self.results.values()))

    @property
    def world_from_ego(self):
        return self.world_state.world_from_ego

    @property
    def world_from_camera(self):
        return self.world_from_cameras["front_camera"] if "front_camera" in self.world_from_cameras else next(iter(self.world_from_cameras.values()))


class InteractiveDriver:
    """Controller/world-state adapter around ordinary WorldRenderer requests."""

    def __init__(
        self,
        asset,
        renderer,
        *,
        view: str = "front",
        camera_name: str = "front_camera",
        timestamp: float | None = None,
        end_policy: str | EndOfSequencePolicy = EndOfSequencePolicy.CLAMP,
        kinematic_config: KinematicConfig | None = None,
    ) -> None:
        if view not in {"front", "surround"}:
            raise ValueError("view must be 'front' or 'surround'")
        self.asset = asset
        self.renderer = renderer
        self.view = view
        self.camera_names = (camera_name,) if view == "front" else SURROUND_CAMERAS
        self.rig = asset.camera_rig if hasattr(asset, "camera_rig") else __import__(
            "splatpilot.runtime.rig", fromlist=["CameraRig"]
        ).CameraRig.derive(asset.frames)
        timestamps = tuple(sorted({float(frame.timestamp) for frame in asset.frames}))
        initial_time = self.rig.initial_time if timestamp is None else min(timestamps, key=lambda value: abs(value - float(timestamp)))
        initial_pose = self.rig.recorded_world_from_ego(asset.frames, initial_time)
        self.clock = SceneClock(initial_time, timestamps[0], timestamps[-1], EndOfSequencePolicy(end_policy))
        self.kinematics = EgoKinematics(initial_pose, kinematic_config)
        available = {frame.camera_name for frame in asset.frames} & set(self.rig.ego_from_camera)
        self._camera_specs = {
            name: min(
                (frame for frame in asset.frames if frame.camera_name == name),
                key=lambda frame: abs(float(frame.timestamp) - initial_time),
            )
            for name in sorted(available)
        }
        missing = set(self.camera_names) - available
        if missing:
            raise ValueError(f"asset has no packaged camera for: {sorted(missing)}")

    @property
    def available_cameras(self) -> tuple[str, ...]:
        """Every packaged rig camera that can be rendered, not only the configured view."""
        return tuple(self._camera_specs)

    def _resolve_cameras(self, camera_names) -> tuple[str, ...]:
        names = tuple(camera_names) if camera_names else self.camera_names
        unknown = set(names) - set(self._camera_specs)
        if unknown:
            raise ValueError(f"unknown cameras for this asset: {sorted(unknown)}")
        return names

    @property
    def world_state(self) -> WorldState:
        return WorldState(self.kinematics.world_from_ego, self.clock.time)

    def reset(self) -> None:
        self.kinematics.reset()
        self.clock.reset()

    def render_world_state(
        self, world_state: WorldState, *, state: EgoState | None = None, camera_names=None,
    ) -> DriveFrame:
        """Render ``world_state`` for the configured view, or for an explicit subset of packaged cameras."""
        start = time.perf_counter()
        results = {}
        poses = {}
        for camera_name in self._resolve_cameras(camera_names):
            spec = self._camera_specs[camera_name]
            pose = self.rig.world_from_camera(world_state.world_from_ego, camera_name)
            poses[camera_name] = pose
            results[camera_name] = self.renderer.render(RenderRequest(
                timestamp=world_state.scene_time,
                camera_name=camera_name,
                world_from_camera=pose,
                camera_intrinsics=spec.intrinsics,
                width=spec.width,
                height=spec.height,
                actor_poses=world_state.actor_pose_overrides,
            ))
        elapsed = max(time.perf_counter() - start, 1e-9)
        return DriveFrame(results, state or self.kinematics.state, world_state, poses, 1.0 / elapsed, elapsed)

    def render_pose(
        self,
        world_from_ego,
        *,
        state: EgoState | None = None,
        scene_time: float | None = None,
        actor_pose_overrides=None,
    ) -> DriveFrame:
        return self.render_world_state(WorldState(
            world_from_ego,
            self.clock.time if scene_time is None else float(scene_time),
            actor_pose_overrides,
        ), state=state)

    def render(self) -> DriveFrame:
        return self.render_world_state(self.world_state, state=self.kinematics.state)

    def step(self, command: ControlCommand, dt: float, *, camera_names=None) -> DriveFrame:
        if command.reset:
            self.reset()
        else:
            self.kinematics.update(command, dt)
            self.clock.advance(dt)
        return self.render_world_state(self.world_state, state=self.kinematics.state, camera_names=camera_names)

    def telemetry(self, frame: DriveFrame) -> str:
        position = frame.world_state.world_from_ego[:3, 3]
        return (
            f"position=({position[0]:.2f}, {position[1]:.2f}, {position[2]:.2f}) "
            f"yaw={math.degrees(frame.state.yaw):.1f}deg speed={frame.state.speed:.2f}m/s "
            f"scene_time={frame.world_state.scene_time:.3f}s render_fps={frame.render_fps:.1f} view={self.view}"
        )
