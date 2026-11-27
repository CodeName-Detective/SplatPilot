from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

GROUND_PATTERN = re.compile(r"ground_chkpnt(\d+)\.pth$")
WORLD_PATTERN = re.compile(r"checkpoint_(\d+)\.pth$")
WORLD_REQUIRED_KEYS = {
    "version", "iteration", "scene", "dynamic", "rng",
    "train_camera_order", "training", "unicycles", "ground",
}


@dataclass(frozen=True)
class CheckpointInfo:
    path: Path
    kind: str
    iteration: int
    valid: bool
    error: str | None = None


def _torch_load(path: Path) -> Any:
    import torch

    kwargs: dict[str, Any] = {"map_location": "cpu", "weights_only": False}
    try:
        return torch.load(path, mmap=True, **kwargs)
    except TypeError:
        return torch.load(path, **kwargs)


def inspect_checkpoint(
    path: str | Path,
    kind: str,
    *,
    expected_iteration: int | None = None,
    load: bool = True,
) -> CheckpointInfo:
    checkpoint = Path(path)
    pattern = GROUND_PATTERN if kind == "ground" else WORLD_PATTERN if kind == "world" else None
    if pattern is None:
        raise ValueError(f"unsupported checkpoint kind: {kind}")
    match = pattern.match(checkpoint.name)
    if not checkpoint.is_file() or match is None:
        return CheckpointInfo(checkpoint, kind, -1, False, "missing file or invalid filename")
    iteration = int(match.group(1))
    if expected_iteration is not None and iteration != expected_iteration:
        return CheckpointInfo(checkpoint, kind, iteration, False, "filename iteration mismatch")
    if not load:
        return CheckpointInfo(checkpoint, kind, iteration, True)
    try:
        state = _torch_load(checkpoint)
        if kind == "ground":
            if not isinstance(state, (tuple, list)) or len(state) != 2:
                raise ValueError("ground checkpoint must be (model_state, iteration)")
            stored_iteration = int(state[1])
        else:
            if not isinstance(state, Mapping):
                raise ValueError("world checkpoint must be a mapping")
            missing = WORLD_REQUIRED_KEYS - set(state)
            if missing:
                raise ValueError(f"missing full-state fields: {sorted(missing)}")
            if int(state["version"]) != 1:
                raise ValueError(f"unsupported checkpoint version: {state['version']}")
            stored_iteration = int(state["iteration"])
            training = state["training"]
            invocation_target = int(training["iterations"])
            if invocation_target < stored_iteration:
                raise ValueError("checkpoint invocation target precedes its completed iteration")
            if int(training["position_lr_max_steps"]) != 30_000:
                raise ValueError("checkpoint does not preserve the validated 30K learning-rate horizon")
            scene = state["scene"]
            if not isinstance(scene, Mapping) or not {"model", "optimizer", "aux"} <= set(scene):
                raise ValueError("checkpoint scene state is incomplete")
            dynamic = state["dynamic"]
            if not isinstance(dynamic, Mapping) or any(
                not isinstance(actor, Mapping) or not {"model", "optimizer", "aux"} <= set(actor)
                for actor in dynamic.values()
            ):
                raise ValueError("checkpoint dynamic actor state is incomplete")
            ground = state["ground"]
            if ground is not None and (
                not isinstance(ground, Mapping) or not {"optimizer", "aux"} <= set(ground)
            ):
                raise ValueError("checkpoint ground optimizer state is incomplete")
            rng = state["rng"]
            if not isinstance(rng, Mapping) or not {"python", "numpy", "torch_cpu", "torch_cuda"} <= set(rng):
                raise ValueError("checkpoint RNG state is incomplete")
            if not isinstance(state["train_camera_order"], list):
                raise ValueError("checkpoint camera order must be a list")
            if not isinstance(state["unicycles"], Mapping):
                raise ValueError("checkpoint unicycle state must be a mapping")
        if stored_iteration != iteration:
            raise ValueError(f"stored iteration {stored_iteration} != filename iteration {iteration}")
    except Exception as exc:
        return CheckpointInfo(checkpoint, kind, iteration, False, str(exc))
    return CheckpointInfo(checkpoint, kind, iteration, True)


def discover_checkpoints(root: str | Path, kind: str, milestones: tuple[int, ...]) -> tuple[CheckpointInfo, ...]:
    directory = Path(root)
    prefix = "ground_chkpnt" if kind == "ground" else "checkpoint_"
    return tuple(
        inspect_checkpoint(directory / f"{prefix}{iteration}.pth", kind, expected_iteration=iteration)
        for iteration in milestones
        if (directory / f"{prefix}{iteration}.pth").exists()
    )
