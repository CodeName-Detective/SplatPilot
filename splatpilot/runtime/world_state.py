from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping


class EndOfSequencePolicy(str, Enum):
    CLAMP = "clamp"
    LOOP = "loop"
    STOP = "stop"


@dataclass(frozen=True)
class WorldState:
    """State supplied by playback, a controller, or an external simulator."""

    world_from_ego: Any
    scene_time: float
    actor_pose_overrides: Mapping[str, Any] | None = None


@dataclass
class SceneClock:
    initial_time: float
    minimum_time: float
    maximum_time: float
    policy: EndOfSequencePolicy = EndOfSequencePolicy.CLAMP

    def __post_init__(self) -> None:
        if self.maximum_time < self.minimum_time:
            raise ValueError("maximum_time must not precede minimum_time")
        if not self.minimum_time <= self.initial_time <= self.maximum_time:
            raise ValueError("initial_time must lie inside the recorded interval")
        self.time = float(self.initial_time)
        self.stopped = False

    def reset(self) -> None:
        self.time = float(self.initial_time)
        self.stopped = False

    def advance(self, dt: float) -> float:
        if self.stopped:
            return self.time
        candidate = self.time + max(0.0, float(dt))
        if candidate <= self.maximum_time:
            self.time = candidate
        elif self.policy is EndOfSequencePolicy.LOOP and self.maximum_time > self.minimum_time:
            span = self.maximum_time - self.minimum_time
            self.time = self.minimum_time + (candidate - self.minimum_time) % span
        else:
            self.time = float(self.maximum_time)
            self.stopped = self.policy is EndOfSequencePolicy.STOP
        return self.time


def recorded_world_state(asset, scene_time: float) -> WorldState:
    """Return recorded ego state; actors remain implicit at ``scene_time``."""
    rig = asset.camera_rig
    return WorldState(rig.recorded_world_from_ego(asset.frames, scene_time), float(scene_time))
