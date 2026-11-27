from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ControlCommand:
    throttle: float = 0.0
    steering: float = 0.0
    reset: bool = False
    quit: bool = False


class ControlSource(Protocol):
    def poll(self) -> ControlCommand: ...


class KeyboardController:
    """OpenCV keyboard input, kept separate from simulation and rendering."""

    def __init__(self, *, delay_ms: int = 1) -> None:
        self.delay_ms = int(delay_ms)

    def poll(self) -> ControlCommand:
        import cv2

        key = cv2.waitKey(self.delay_ms) & 0xFF
        if key in (ord("q"), 27):
            return ControlCommand(quit=True)
        if key == ord("r"):
            return ControlCommand(reset=True)
        if key == ord("w"):
            return ControlCommand(throttle=1.0)
        if key == ord("s"):
            return ControlCommand(throttle=-1.0)
        if key == ord("a"):
            return ControlCommand(steering=-1.0)
        if key == ord("d"):
            return ControlCommand(steering=1.0)
        return ControlCommand()


def parse_script(specification: str) -> tuple[ControlCommand, ...]:
    """Parse a deterministic demonstration script such as ``w:20,wa:10``."""
    commands: list[ControlCommand] = []
    for raw_segment in specification.split(","):
        segment = raw_segment.strip().lower()
        if not segment:
            continue
        keys, separator, count_text = segment.partition(":")
        if not separator or not count_text.isdigit() or int(count_text) <= 0:
            raise ValueError(f"invalid control-script segment: {raw_segment!r}")
        unknown = set(keys) - set("wsadrq")
        if unknown:
            raise ValueError(f"unknown scripted controls: {sorted(unknown)}")
        command = ControlCommand(
            throttle=float("w" in keys) - float("s" in keys),
            steering=float("d" in keys) - float("a" in keys),
            reset="r" in keys,
            quit="q" in keys,
        )
        commands.extend(command for _ in range(int(count_text)))
    if not commands:
        raise ValueError("control script must contain at least one frame")
    return tuple(commands)


class ScriptedController:
    """Deterministic control source used for headless demos and regression tests."""

    def __init__(self, commands: tuple[ControlCommand, ...]) -> None:
        self.commands = commands
        self.index = 0

    def poll(self) -> ControlCommand:
        if self.index >= len(self.commands):
            return ControlCommand(quit=True)
        command = self.commands[self.index]
        self.index += 1
        return command
