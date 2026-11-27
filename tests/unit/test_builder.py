from splatpilot.configs import DEFAULT_TRAINING_CONFIG
import json
from pathlib import Path

import pytest
import torch

from splatpilot.build import SceneBuilder, StageDecision
from splatpilot.core.types import PreparedScene
from splatpilot.datasets.kitscenes.preprocessing import PreparationStatus


class FakeDataset:
    """Minimal adapter: the raw source is a directory, preparation writes a marker."""

    name = "kitscenes"

    def __init__(self, source: Path, masks: Path, *, external_prepared: Path | None = None) -> None:
        self.source = source
        self.masks = masks
        self.external_prepared = external_prepared
        self.prepare_calls: list[dict] = []

    def resolve_scene(self, scene_id: str) -> Path:
        assert scene_id == self.source.name
        return self.source

    def validate_scene(self, scene_id: str) -> None:
        assert scene_id == self.source.name

    def preparation_status(self, scene_id: str, prepared: Path, staging: Path) -> PreparationStatus:
        if self.external_prepared is not None:
            return PreparationStatus("complete", self.external_prepared, staging, (), "external override")
        if (prepared / "prepared.ok").exists():
            return PreparationStatus("complete", prepared, staging, ("images",), "marker present")
        if prepared.exists():
            return PreparationStatus("invalid", prepared, staging, (), "marker missing")
        if staging.exists():
            return PreparationStatus("staging", prepared, staging, ("images",), "staging exists")
        return PreparationStatus("missing", prepared, staging, (), "no preparation exists")

    def prepare_scene(self, scene_id: str, prepared: Path, staging: Path, *, device: str, replace_existing: bool) -> PreparedScene:
        self.prepare_calls.append({"device": device, "replace_existing": replace_existing})
        staging.mkdir(parents=True, exist_ok=True)
        (staging / "prepared.ok").write_text(scene_id)
        if prepared.exists():
            assert replace_existing
            prepared.rename(prepared.with_name("prepared_scene.replaced"))
        staging.rename(prepared)
        return PreparedScene(scene_id=scene_id, source_path=prepared, metadata={})

    def validate_prepared_scene(self, scene_path: Path) -> None:
        assert (scene_path / "prepared.ok").exists(), scene_path

    def canonical_ego_masks(self):
        return {"camera": self.masks / "camera.png"}

    def canonical_ego_training_masks(self):
        return {"camera": self.masks / "camera.png"}

    def build_ego_assets(self, scene_path: Path, output_path: Path) -> Path:
        assert (scene_path / "prepared.ok").exists()
        output_path.mkdir(parents=True, exist_ok=True)
        (output_path / "valid").write_text("ok")
        return output_path

    def validate_ego_assets(self, output_path: Path) -> None:
        if not (output_path / "valid").exists():
            raise FileNotFoundError(output_path)


class FakeBackend:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def train_ground(self, cfg, **kwargs) -> None:
        self.calls.append("ground")
        raise RuntimeError("stop before training")


def _world_state(iteration: int) -> dict:
    return {
        "version": 1, "iteration": iteration,
        "scene": {"model": (), "optimizer": {}, "aux": None},
        "dynamic": {}, "ground": None,
        "rng": {"python": (), "numpy": (), "torch_cpu": None, "torch_cuda": None},
        "train_camera_order": [],
        "training": {"iterations": 30_000, "position_lr_max_steps": 30_000},
        "unicycles": {},
    }


def _builder(tmp_path: Path, **dataset_kwargs) -> tuple[SceneBuilder, str, Path]:
    scene_id = "scene"
    source = tmp_path / "source" / scene_id
    source.mkdir(parents=True)
    masks = tmp_path / "masks"
    masks.mkdir()
    defaults = DEFAULT_TRAINING_CONFIG
    builder = SceneBuilder(
        dataset=FakeDataset(source, masks, **dataset_kwargs), backend=FakeBackend(),
        build_root=tmp_path / "builds", defaults_path=defaults, gpu="1",
    )
    return builder, scene_id, tmp_path / "builds" / "kitscenes" / scene_id


def _decisions(plan) -> dict[str, StageDecision]:
    return {item.stage: item.decision for item in plan.actions}


def _reason(plan, stage: str) -> str:
    return next(item.reason for item in plan.actions if item.stage == stage)


def test_fresh_dry_run_plans_all_stages_without_writes(tmp_path: Path) -> None:
    builder, scene_id, build = _builder(tmp_path)
    plan = builder.build(scene_id, dry_run=True)
    decisions = _decisions(plan)
    assert [item.stage for item in plan.actions] == ["prepare", "pca", "ground", "world", "export"]
    assert decisions["prepare"] is StageDecision.RUN
    assert decisions["pca"] is StageDecision.RUN
    assert decisions["ground"] is StageDecision.RUN
    assert decisions["world"] is StageDecision.RUN
    assert decisions["export"] is StageDecision.RUN
    assert plan.prepared_scene == build / "intermediate" / "prepared_scene"
    assert "prepared:" in plan.format()
    assert not build.exists()


def test_build_prepares_under_build_root_then_reuses_preparation(tmp_path: Path) -> None:
    builder, scene_id, build = _builder(tmp_path)
    with pytest.raises(RuntimeError, match="stop before training"):
        builder.build(scene_id)
    prepared = build / "intermediate" / "prepared_scene"
    assert (prepared / "prepared.ok").read_text() == scene_id
    assert not (build / "intermediate" / "prepared_scene.staging").exists()
    assert builder.dataset.prepare_calls == [{"device": "cuda:1", "replace_existing": False}]
    assert (build / "intermediate" / "ego" / "pca" / "valid").exists()
    assert not list((tmp_path / "source").rglob("prepared.ok"))

    plan = builder.plan(scene_id)
    decisions = _decisions(plan)
    assert decisions["prepare"] is StageDecision.SKIP and decisions["pca"] is StageDecision.SKIP
    assert decisions["ground"] is StageDecision.RUN
    with pytest.raises(RuntimeError, match="stop before training"):
        builder.build(scene_id)
    assert len(builder.dataset.prepare_calls) == 1


def test_incomplete_staging_resumes_and_invalid_promoted_blocks(tmp_path: Path) -> None:
    builder, scene_id, build = _builder(tmp_path)
    (build / "intermediate" / "prepared_scene.staging").mkdir(parents=True)
    assert _decisions(builder.plan(scene_id))["prepare"] is StageDecision.RESUME

    (build / "intermediate" / "prepared_scene.staging").rmdir()
    (build / "intermediate" / "prepared_scene").mkdir(parents=True)
    plan = builder.plan(scene_id)
    assert _decisions(plan)["prepare"] is StageDecision.BLOCKED
    assert "--force-stage prepare" in _reason(plan, "prepare")
    assert plan.blocked
    with pytest.raises(RuntimeError):
        builder.build(scene_id)


def test_force_prepare_rebuilds_only_when_nothing_depends_on_it(tmp_path: Path) -> None:
    builder, scene_id, build = _builder(tmp_path)
    prepared = build / "intermediate" / "prepared_scene"
    prepared.mkdir(parents=True)
    (prepared / "prepared.ok").write_text("old")
    pca = build / "intermediate" / "ego" / "pca"
    pca.mkdir(parents=True)
    (pca / "valid").write_text("stale")
    plan = builder.plan(scene_id, force_stages=frozenset({"prepare"}))
    assert _decisions(plan)["prepare"] is StageDecision.RUN
    assert _decisions(plan)["pca"] is StageDecision.RUN  # PCA derives from the prepared images
    assert "regenerate" in _reason(plan, "pca")
    with pytest.raises(RuntimeError, match="stop before training"):
        builder.build(scene_id, force_stages=frozenset({"prepare"}))
    assert builder.dataset.prepare_calls[-1]["replace_existing"] is True
    assert (prepared / "prepared.ok").read_text() == scene_id
    assert (build / "intermediate" / "prepared_scene.replaced" / "prepared.ok").read_text() == "old"

    ground = build / "checkpoints" / "ground"
    ground.mkdir(parents=True, exist_ok=True)
    torch.save(({}, 30_000), ground / "ground_chkpnt30000.pth")
    plan = builder.plan(scene_id, force_stages=frozenset({"prepare"}))
    assert _decisions(plan)["prepare"] is StageDecision.BLOCKED
    assert "invalidate" in _reason(plan, "prepare")


def test_external_prepared_scene_override_skips_preparation(tmp_path: Path) -> None:
    external = tmp_path / "external_prepared"
    external.mkdir()
    (external / "prepared.ok").write_text("scene")
    builder, scene_id, build = _builder(tmp_path, external_prepared=external)
    plan = builder.plan(scene_id)
    assert _decisions(plan)["prepare"] is StageDecision.SKIP
    assert plan.prepared_scene == external
    plan = builder.plan(scene_id, force_stages=frozenset({"prepare"}))
    assert _decisions(plan)["prepare"] is StageDecision.BLOCKED
    with pytest.raises(RuntimeError, match="stop before training"):
        builder.build(scene_id)
    assert builder.dataset.prepare_calls == []
    state = json.loads((build / "build_state.json").read_text()) if (build / "build_state.json").exists() else None
    assert state is None  # training aborted before state was written
    assert (build / "intermediate" / "effective_config.yaml").exists()


def test_ground_30k_skips_and_world_7k_resumes_at_7001(tmp_path: Path) -> None:
    builder, scene_id, build = _builder(tmp_path)
    ground = build / "checkpoints" / "ground"
    world = build / "checkpoints" / "world"
    ground.mkdir(parents=True)
    world.mkdir(parents=True)
    torch.save(({}, 30_000), ground / "ground_chkpnt30000.pth")
    torch.save(_world_state(7_000), world / "checkpoint_7000.pth")
    plan = builder.plan(scene_id)
    decisions = _decisions(plan)
    assert decisions["ground"] is StageDecision.SKIP
    assert decisions["world"] is StageDecision.RESUME
    assert "7001" in _reason(plan, "world")


def test_world_15k_is_latest_and_world_30k_is_idempotent(tmp_path: Path) -> None:
    builder, scene_id, build = _builder(tmp_path)
    world = build / "checkpoints" / "world"
    world.mkdir(parents=True)
    torch.save(_world_state(7_000), world / "checkpoint_7000.pth")
    torch.save(_world_state(15_000), world / "checkpoint_15000.pth")
    plan = builder.plan(scene_id)
    assert _decisions(plan)["world"] is StageDecision.RESUME
    assert "15001" in _reason(plan, "world")

    torch.save(_world_state(30_000), world / "checkpoint_30000.pth")
    plan = builder.plan(scene_id)
    assert _decisions(plan)["world"] is StageDecision.SKIP


def test_invalid_checkpoint_blocks_instead_of_being_overwritten(tmp_path: Path) -> None:
    builder, scene_id, build = _builder(tmp_path)
    world = build / "checkpoints" / "world"
    world.mkdir(parents=True)
    torch.save({"iteration": 7_000}, world / "checkpoint_7000.pth")
    plan = builder.plan(scene_id)
    assert _decisions(plan)["world"] is StageDecision.BLOCKED


def test_force_refuses_to_overwrite_valid_final_checkpoint(tmp_path: Path) -> None:
    builder, scene_id, build = _builder(tmp_path)
    world = build / "checkpoints" / "world"
    world.mkdir(parents=True)
    torch.save(_world_state(30_000), world / "checkpoint_30000.pth")
    plan = builder.plan(scene_id, force_stages=frozenset({"world"}))
    assert _decisions(plan)["world"] is StageDecision.BLOCKED


def test_until_stops_after_requested_stage(tmp_path: Path) -> None:
    builder, scene_id, build = _builder(tmp_path)
    plan = builder.build(scene_id, until="pca")
    decisions = _decisions(plan)
    assert decisions["prepare"] is StageDecision.SKIP and decisions["pca"] is StageDecision.SKIP
    assert (build / "intermediate" / "prepared_scene" / "prepared.ok").exists()
    assert (build / "intermediate" / "ego" / "pca" / "valid").exists()
    assert builder.backend.calls == []
    assert json.loads((build / "build_state.json").read_text())["actions"][2]["reason"].startswith("not requested")
    with pytest.raises(ValueError):
        builder.build(scene_id, until="bogus")
