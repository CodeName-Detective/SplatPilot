from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .controls import ControlCommand


@dataclass(frozen=True)
class KinematicConfig:
    acceleration: float = 5.0
    coasting_deceleration: float = 2.0
    max_forward_speed: float = 15.0
    max_reverse_speed: float = 5.0
    yaw_rate_degrees: float = 45.0


@dataclass(frozen=True)
class EgoState:
    local_x: float = 0.0
    local_z: float = 0.0
    yaw: float = 0.0
    speed: float = 0.0


class EgoKinematics:
    """Small planar ego model outside the renderer backend.

    The packaged front-camera convention uses local +Z as longitudinal and +Y
    as the yaw axis. The model stores motion relative to the recorded initial
    ego pose, so reset is exact and camera extrinsics remain fixed.
    """

    def __init__(self, initial_world_from_ego, config: KinematicConfig | None = None) -> None:
        self.initial_world_from_ego = np.asarray(initial_world_from_ego, dtype=np.float64).copy()
        if self.initial_world_from_ego.shape != (4, 4):
            raise ValueError("initial_world_from_ego must be a 4x4 matrix")
        self.config = config or KinematicConfig()
        self.state = EgoState()

    def reset(self) -> None:
        self.state = EgoState()

    @staticmethod
    def _toward_zero(value: float, amount: float) -> float:
        if value > 0.0:
            return max(0.0, value - amount)
        return min(0.0, value + amount)

    def update(self, command: ControlCommand, dt: float) -> EgoState:
        if command.reset:
            self.reset()
            return self.state
        dt = max(0.0, min(float(dt), 0.25))
        speed = self.state.speed
        if command.throttle:
            speed += float(command.throttle) * self.config.acceleration * dt
        else:
            speed = self._toward_zero(speed, self.config.coasting_deceleration * dt)
        speed = min(self.config.max_forward_speed, max(-self.config.max_reverse_speed, speed))

        yaw = self.state.yaw + math.radians(self.config.yaw_rate_degrees) * float(command.steering) * dt
        local_x = self.state.local_x + math.sin(yaw) * speed * dt
        local_z = self.state.local_z + math.cos(yaw) * speed * dt
        self.state = EgoState(local_x=local_x, local_z=local_z, yaw=yaw, speed=speed)
        return self.state

    @property
    def world_from_ego(self) -> np.ndarray:
        cosine, sine = math.cos(self.state.yaw), math.sin(self.state.yaw)
        relative = np.array(
            [
                [cosine, 0.0, sine, self.state.local_x],
                [0.0, 1.0, 0.0, 0.0],
                [-sine, 0.0, cosine, self.state.local_z],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return self.initial_world_from_ego @ relative
