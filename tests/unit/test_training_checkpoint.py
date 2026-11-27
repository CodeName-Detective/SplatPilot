from pathlib import Path

import torch

from splatpilot.backends.hugsim.training.checkpoint import inspect_checkpoint


def test_ground_checkpoint_iteration_is_authoritative(tmp_path: Path) -> None:
    path = tmp_path / "ground_chkpnt30000.pth"
    torch.save(({"model": "state"}, 30_000), path)
    info = inspect_checkpoint(path, "ground", expected_iteration=30_000)
    assert info.valid
    assert info.iteration == 30_000


def _world_state(iteration: int) -> dict:
    return {
        "version": 1,
        "iteration": iteration,
        "scene": {"model": (), "optimizer": {}, "aux": None},
        "dynamic": {},
        "ground": None,
        "rng": {"python": (), "numpy": (), "torch_cpu": None, "torch_cuda": None},
        "train_camera_order": [],
        "training": {"iterations": 30_000, "position_lr_max_steps": 30_000},
        "unicycles": {},
    }


def test_full_world_checkpoint_schema_and_iteration(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint_15000.pth"
    torch.save(_world_state(15_000), path)
    assert inspect_checkpoint(path, "world", expected_iteration=15_000).valid


def test_validated_two_step_7k_checkpoint_is_resume_compatible(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint_7000.pth"
    state = _world_state(7_000)
    state["training"]["iterations"] = 7_000
    torch.save(state, path)
    assert inspect_checkpoint(path, "world", expected_iteration=7_000).valid


def test_world_checkpoint_rejects_incomplete_or_wrong_horizon(tmp_path: Path) -> None:
    incomplete = tmp_path / "checkpoint_7000.pth"
    torch.save({"version": 1, "iteration": 7_000}, incomplete)
    assert not inspect_checkpoint(incomplete, "world").valid

    wrong_horizon = tmp_path / "checkpoint_15000.pth"
    state = _world_state(15_000)
    state["training"]["position_lr_max_steps"] = 15_000
    torch.save(state, wrong_horizon)
    assert not inspect_checkpoint(wrong_horizon, "world").valid
