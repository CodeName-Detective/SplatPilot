import numpy as np

from splatpilot.runtime.world_state import EndOfSequencePolicy, SceneClock, WorldState


def test_scene_clock_end_policies() -> None:
    clamp = SceneClock(0.0, 0.0, 1.0, EndOfSequencePolicy.CLAMP)
    assert clamp.advance(2.0) == 1.0
    loop = SceneClock(0.0, 0.0, 1.0, EndOfSequencePolicy.LOOP)
    assert loop.advance(1.25) == 0.25
    stop = SceneClock(0.0, 0.0, 1.0, EndOfSequencePolicy.STOP)
    assert stop.advance(2.0) == 1.0 and stop.stopped


def test_world_state_keeps_ego_time_and_overrides_independent() -> None:
    override = {"7": np.eye(4)}
    state = WorldState(np.eye(4), 1.5, override)
    assert state.scene_time == 1.5
    assert state.actor_pose_overrides is override
