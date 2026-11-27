"""Generated SeamSeg predictions flow through actor extraction and preparation (fake generator, no weights)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from splatpilot.datasets.kitscenes.adapter import KITScenesAdapter
from splatpilot.datasets.kitscenes.preprocessing import PreparationSettings, load_raw_scene, prepare_scene, preparation_identity
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction import ActorExtractionConfig, extract_actors
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction import pipeline as pipeline_module
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.instances import (
    GENERATION_MANIFEST_NAME, SEAMSEG_GENERATOR, SOURCE_DATASET_SUPPLIED, SOURCE_GENERATED, SeamSegGenerationUnavailable,
)
from splatpilot.datasets.kitscenes.preprocessing.prepare import MANIFEST_NAME

from . import kitscenes_synthetic as synth

SETTINGS = PreparationSettings(downsample=synth.DOWNSAMPLE, lidar_total=400, ground_total=400, allow_unverified_segmenter_revision=True)
AUTO = ActorExtractionConfig(seamseg_source="auto")
AUTO_SETTINGS = PreparationSettings(
    downsample=synth.DOWNSAMPLE, lidar_total=400, ground_total=400, allow_unverified_segmenter_revision=True, actor_extraction=AUTO,
)


def _hide_dataset_predictions(raw_root: Path, tmp_path: Path) -> Path:
    """Move the synthetic dataset-supplied files away so the policy has to generate."""
    dataset = raw_root / synth.SEQUENCE_ID / "processed" / "seamseg_instances"
    hidden = tmp_path / "hidden_predictions"
    shutil.move(str(dataset), str(hidden))
    return hidden


def _fake_generator_factory(hidden: Path, calls: list):
    def factory(raw, config, frames, *, seamseg_weights=None, device="cuda:0", log=print):
        holder: dict = {}

        def generate(target: Path) -> dict:
            calls.append((target, seamseg_weights, device))
            files: dict = {}
            for camera in config.cameras:
                shutil.copytree(hidden / camera, target / camera, dirs_exist_ok=True)
                files[camera] = {
                    str(frame): {"sha256": hashlib.sha256((target / camera / f"{frame:010d}.json").read_bytes()).hexdigest(), "instances": 1}
                    for frame in frames
                }
            manifest = {
                "generation_id": "fake" * 8, "producer_version": SEAMSEG_GENERATOR["producer_version"], "status": "experimental",
                "upstream": {"commit": SEAMSEG_GENERATOR["upstream_commit"]}, "weights": {"kind": "snapshot", "snapshot_sha256": SEAMSEG_GENERATOR["weights_sha256"]},
                "inference": SEAMSEG_GENERATOR["inference"], "export": SEAMSEG_GENERATOR["export"], "software": {},
                "cameras": list(config.cameras), "frames": list(frames), "files": files,
            }
            (target / GENERATION_MANIFEST_NAME).write_text(json.dumps(manifest))
            holder["manifest"] = manifest
            return manifest

        generate.manifest_holder = holder
        return generate

    return factory


def test_extract_actors_generates_when_dataset_predictions_are_missing(tmp_path: Path, monkeypatch) -> None:
    raw_root = synth.write_raw_scene(tmp_path / "raw")
    synth.write_seamseg_instances(raw_root)
    hidden = _hide_dataset_predictions(raw_root, tmp_path)
    raw = load_raw_scene(raw_root, synth.SCENE_ID)
    calls: list = []
    monkeypatch.setattr(pipeline_module, "seamseg_generator", _fake_generator_factory(hidden, calls))
    output = tmp_path / "build" / "actor_extraction"
    # the default policy never generates
    with pytest.raises(FileNotFoundError, match="incomplete"):
        extract_actors(raw, output, ActorExtractionConfig(), log=lambda _: None, seamseg_weights=tmp_path / "w.zip", device="cpu")
    assert calls == []
    logged: list[str] = []
    _, summary = extract_actors(raw, output, AUTO, log=logged.append, seamseg_weights=tmp_path / "w.zip", device="cpu")
    assert summary.tracks_2d == 2
    assert any("GENERATED (EXPERIMENTAL" in line for line in logged)
    assert calls == [(tmp_path / "build" / "preprocessing" / "seamseg_instances", tmp_path / "w.zip", "cpu")]
    source = json.loads((output / "seamseg_source.json").read_text())
    assert source["source"] == SOURCE_GENERATED and source["directory"] == "preprocessing/seamseg_instances"
    assert source["generation"]["generator"] == SEAMSEG_GENERATOR and source["generation"]["generation_id"] == "fake" * 8
    assert source["generation"]["status"] == "experimental"
    # the raw dataset was never written to
    assert not (raw_root / synth.SEQUENCE_ID / "processed" / "seamseg_instances").exists()
    # a second run reuses the generated set without calling the generator again
    extract_actors(raw, output, AUTO, log=lambda _: None)
    assert len(calls) == 1
    # tampering with a generated file breaks its recorded digest: the set is regenerated, never adopted
    victim = tmp_path / "build" / "preprocessing" / "seamseg_instances" / synth.SEAMSEG_CAMERAS[0] / "0000000000.json"
    victim.write_text(victim.read_text() + "\n")
    extract_actors(raw, output, AUTO, log=lambda _: None)
    assert len(calls) == 2


def test_extract_actors_fails_clearly_without_weights(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("SPLATPILOT_SEAMSEG_WEIGHTS", raising=False)
    raw_root = synth.write_raw_scene(tmp_path / "raw")
    synth.write_seamseg_instances(raw_root)
    _hide_dataset_predictions(raw_root, tmp_path)
    raw = load_raw_scene(raw_root, synth.SCENE_ID)
    with pytest.raises(SeamSegGenerationUnavailable, match="not supplied"):
        extract_actors(raw, tmp_path / "build" / "actor_extraction", ActorExtractionConfig(seamseg_source="generate"), log=lambda _: None)
    with pytest.raises(SeamSegGenerationUnavailable, match="does not exist"):
        extract_actors(raw, tmp_path / "build" / "actor_extraction", AUTO, log=lambda _: None, seamseg_weights=tmp_path / "missing.zip")


def test_prepare_scene_records_generated_source_in_identity(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("plyfile")
    raw_root = synth.write_raw_scene(tmp_path / "raw")
    synth.write_seamseg_instances(raw_root)
    hidden = _hide_dataset_predictions(raw_root, tmp_path)
    raw = load_raw_scene(raw_root, synth.SCENE_ID)
    identity = preparation_identity(raw, AUTO_SETTINGS, actor_mode="extract")
    assert identity["seamseg"]["plan"] == SOURCE_GENERATED and identity["seamseg"]["generator"]["producer_version"]
    assert identity["raw_fingerprint"]["seamseg_sha256"] == {camera: {} for camera in synth.SEAMSEG_CAMERAS}
    calls: list = []
    monkeypatch.setattr(pipeline_module, "seamseg_generator", _fake_generator_factory(hidden, calls))
    build = tmp_path / "build" / "intermediate"
    report = prepare_scene(
        raw, prepared=build / "prepared_scene", staging=build / "prepared_scene.staging", actor_mode="extract",
        segmenter_factory=synth.FakeSegmenter, settings=AUTO_SETTINGS, log=lambda _: None, seamseg_weights=tmp_path / "w.zip", device="cpu",
    )
    assert report.valid
    manifest = json.loads((build / "prepared_scene" / MANIFEST_NAME).read_text())
    assert manifest["identity"]["seamseg"]["plan"] == SOURCE_GENERATED
    assert manifest["identity"]["seamseg"]["generator"] == SEAMSEG_GENERATOR
    assert (build / "prepared_scene" / "preprocessing" / "seamseg_instances" / GENERATION_MANIFEST_NAME).is_file()
    source = json.loads((build / "prepared_scene" / "actor_extraction" / "seamseg_source.json").read_text())
    assert source["source"] == SOURCE_GENERATED
    # dataset-supplied preparations keep an identity without generator (so they stay valid)
    shutil.copytree(hidden, raw_root / synth.SEQUENCE_ID / "processed" / "seamseg_instances")
    identity = preparation_identity(raw, AUTO_SETTINGS, actor_mode="extract")
    assert "plan" not in identity["seamseg"] and "generator" not in identity["seamseg"]
    assert set(identity["seamseg"]) == {"source_mode", "producer"}  # unchanged identity for dataset-supplied clips
    # no absolute path leaks into the manifest
    text = json.dumps(manifest)
    assert str(tmp_path) not in text


def test_adapter_validation_checks_generation_requirements_up_front(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("SPLATPILOT_SEAMSEG_WEIGHTS", raising=False)
    raw_root = synth.write_raw_scene(tmp_path / "raw")
    synth.write_seamseg_instances(raw_root)
    adapter = KITScenesAdapter(raw_root, settings=SETTINGS)
    assert adapter.settings.actor_extraction.seamseg_source == "existing"
    adapter.validate_scene(synth.SCENE_ID)  # dataset-supplied files are complete
    _hide_dataset_predictions(raw_root, tmp_path)
    with pytest.raises(FileNotFoundError, match="incomplete"):
        adapter.validate_scene(synth.SCENE_ID)  # the default never falls back to generation
    auto = KITScenesAdapter(raw_root, settings=SETTINGS, seamseg_source="auto")
    assert auto.settings.actor_extraction.seamseg_source == "auto" and auto.settings.downsample == synth.DOWNSAMPLE
    with pytest.raises(SeamSegGenerationUnavailable, match="not supplied"):
        auto.validate_scene(synth.SCENE_ID)
    weights = tmp_path / "seamseg_r50_vistas.zip"
    weights.write_bytes(b"not verified until loaded")
    KITScenesAdapter(raw_root, settings=SETTINGS, seamseg_weights=weights, seamseg_source="generate").validate_scene(synth.SCENE_ID)
    with pytest.raises(ValueError, match="unknown SeamSeg source mode"):
        KITScenesAdapter(raw_root, seamseg_source="maybe")


def test_build_cli_exposes_explicit_source_selection(tmp_path: Path) -> None:
    import argparse

    from splatpilot.build.cli_args import add_build_arguments

    parser = argparse.ArgumentParser()
    add_build_arguments(parser, default_build_root=tmp_path)
    args = parser.parse_args(["--dataset", "kitscenes", "--scene", "x_f000_001"])
    assert args.seamseg_source == "existing" and args.seamseg_weights is None
    args = parser.parse_args(["--dataset", "kitscenes", "--scene", "x_f000_001", "--seamseg-source", "generate", "--seamseg-weights", "w.zip"])
    assert args.seamseg_source == "generate" and args.seamseg_weights == Path("w.zip")
    with pytest.raises(SystemExit):
        parser.parse_args(["--dataset", "kitscenes", "--scene", "x_f000_001", "--seamseg-source", "silent"])
    help_text = parser.format_help()
    assert "EXPERIMENTAL" in help_text and "existing (default" in help_text


def test_build_cli_actor_extraction_preset_and_experimental_physical_flag(tmp_path: Path) -> None:
    import argparse

    from splatpilot.build.cli_args import _preparation_settings, add_build_arguments

    parser = argparse.ArgumentParser()
    add_build_arguments(parser, default_build_root=tmp_path)
    base = ["--dataset", "kitscenes", "--scene", "x_f000_001"]
    default = _preparation_settings(parser.parse_args(base), parser)
    assert default.actor_representation == "historical" and default.actor_extraction.completion.enabled is False
    improved = _preparation_settings(parser.parse_args(base + ["--actor-extraction-config", "improved"]), parser)
    assert improved.actor_extraction.completion.enabled and improved.actor_extraction.motion_filter.enabled
    assert improved.actor_extraction.tracking3d.mode == "world_cv" and improved.actor_extraction.ego_mask.enabled
    physical = _preparation_settings(parser.parse_args(base + ["--experimental-physical-actors"]), parser)
    assert physical.actor_representation == "physical"
    with pytest.raises(SystemExit):
        _preparation_settings(parser.parse_args(base + ["--experimental-physical-actors", "--no-actors"]), parser)
    with pytest.raises(SystemExit):
        _preparation_settings(parser.parse_args(base + ["--actor-extraction-config", "no-such-preset"]), parser)
