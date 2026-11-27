import numpy as np
import pytest

from splatpilot.interactive.controls import ControlCommand, KeyboardController, ScriptedController, parse_script
from splatpilot.interactive.kinematics import EgoKinematics


def test_forward_steer_and_reset() -> None:
    model = EgoKinematics(np.eye(4))
    forward = model.update(ControlCommand(throttle=1.0), 0.1)
    assert forward.speed > 0.0
    assert forward.local_z > 0.0
    turned = model.update(ControlCommand(throttle=1.0, steering=-1.0), 0.1)
    assert turned.yaw < 0.0
    assert turned.local_x < 0.0
    model.update(ControlCommand(reset=True), 0.1)
    np.testing.assert_allclose(model.world_from_ego, np.eye(4))
    assert model.state.speed == 0.0


def test_reverse_and_speed_limits() -> None:
    model = EgoKinematics(np.eye(4))
    for _ in range(200):
        model.update(ControlCommand(throttle=-1.0), 0.1)
    assert model.state.speed == -model.config.max_reverse_speed
    assert model.state.local_z < 0.0


def test_scripted_controller_is_modular_and_deterministic() -> None:
    commands = parse_script("w:2,wa:1,r:1")
    controller = ScriptedController(commands)
    assert controller.poll() == ControlCommand(throttle=1.0)
    assert controller.poll() == ControlCommand(throttle=1.0)
    assert controller.poll() == ControlCommand(throttle=1.0, steering=-1.0)
    assert controller.poll().reset
    assert controller.poll().quit


@pytest.mark.parametrize("value", ("", "w", "x:2", "w:0"))
def test_invalid_control_script(value: str) -> None:
    with pytest.raises(ValueError):
        parse_script(value)


@pytest.mark.parametrize(("key", "expected"), (
    ("w", ControlCommand(throttle=1.0)),
    ("s", ControlCommand(throttle=-1.0)),
    ("a", ControlCommand(steering=-1.0)),
    ("d", ControlCommand(steering=1.0)),
    ("r", ControlCommand(reset=True)),
    ("q", ControlCommand(quit=True)),
))
def test_keyboard_mapping(monkeypatch, key: str, expected: ControlCommand) -> None:
    import cv2

    monkeypatch.setattr(cv2, "waitKey", lambda _: ord(key))
    assert KeyboardController().poll() == expected
