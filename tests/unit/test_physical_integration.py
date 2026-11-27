"""Integrated preparation: physical association, physical actors, motion-aware removal policy and routing masks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.unit import kitscenes_synthetic as synth

pytest.importorskip("plyfile")


def _prepare(tmp_path: Path, name: str, **overrides):
    overrides.setdefault("actor_representation", "physical")   # the experimental layer under test (default is historical)
    from splatpilot.datasets.kitscenes.preprocessing import PreparationSettings, load_raw_scene, prepare_scene

    raw_root = tmp_path / "raw"
    if not raw_root.exists():
        synth.write_raw_scene(raw_root, frames=6, actor_grid=4)   # 64-point vehicle: reaches the IDENTITY_ANCHOR role (>= 40 points)
        synth.write_seamseg_instances(raw_root, frames=6)
    raw = load_raw_scene(raw_root, f"{synth.SEQUENCE_ID}_f000_005")   # six selected frames (SCENE_ID selects only two)
    settings = PreparationSettings(downsample=synth.DOWNSAMPLE, lidar_total=400, ground_total=400, allow_unverified_segmenter_revision=True, **overrides)
    build = tmp_path / name
    report = prepare_scene(raw, prepared=build / "prepared_scene", staging=build / "staging", actor_mode="extract",
                           segmenter_factory=synth.FakeVehicleSegmenter, settings=settings, log=lambda _: None)
    assert report.valid
    return raw, build / "prepared_scene"


def test_integrated_preparation_products_and_manifest(tmp_path: Path) -> None:
    from splatpilot.datasets.kitscenes.preprocessing import STAGES
    from splatpilot.datasets.kitscenes.preprocessing.masks import load_view_masks
    from splatpilot.datasets.kitscenes.preprocessing.physical_actors import load_physical_actors
    from splatpilot.datasets.kitscenes.preprocessing.physical_association import load_chains_report
    from splatpilot.datasets.kitscenes.preprocessing.removal_policy import load_plan

    raw, prepared = _prepare(tmp_path, "build")
    manifest = json.loads((prepared / "preparation_manifest.json").read_text())
    assert manifest["version"] == 5 and tuple(manifest["stages"]) == STAGES
    # historical layer preserved next to the physical layer
    assert (prepared / "actor_annotations.json").is_file() and (prepared / "physical_actor_annotations.json").is_file()
    assert (prepared / "actor_extraction" / "car_3d_observations.json").is_file()
    report = load_chains_report(prepared / "physical_association")
    assert report["algorithm"]["version"] == "v2.0" and report["input_identity"] and manifest["stages"]["physical_association"]["chains"] == len(report["chains"])
    for name in ("observations.json", "cannot_links.json", "quality_summary.json"):
        assert (prepared / "physical_association" / name).is_file()
    actors_payload, states = load_physical_actors(prepared / "physical_actors")
    assert actors_payload["version"] == "handoff-1.0" and (prepared / "physical_actors" / "geometry.json").is_file() and (prepared / "physical_actors" / "provenance.json").is_file()
    dynamic = [a for a in actors_payload["actors"] if a["hugsim_actor"]]
    physical = json.loads((prepared / "physical_actor_annotations.json").read_text())
    assert set(physical) == {a["persistent_actor_id"] for a in dynamic}
    for aid, actor in physical.items():
        fa = actor["frame_annotations"]
        assert len(fa["frame_idx"]) == len(fa["obj_to_world"]) == len(fa["box_size"]) == len(fa["provenance"])
        assert len(set(fa["frame_idx"])) == len(fa["frame_idx"])            # one state per frame, whatever the camera count
        assert len(set(map(tuple, fa["box_size"]))) == 1                    # stable dimensions
        assert actor["geometry_confidence"] in ("high", "medium", "low", "prior") and actor["motion"]["state"] == "dynamic"
    # meta_data selects the physical representation
    meta = json.loads((prepared / "meta_data.json").read_text())
    assert meta["actor_representation"] == "physical" and set(meta["verts"]) == set(physical)
    assert meta["actor_annotation_files"] == {"historical": "actor_annotations.json", "physical": "physical_actor_annotations.json"}
    # removal policy: decisions with provenance and the manifest layer breakdown
    plan = load_plan(prepared / "removal_policy")
    policy = json.loads((prepared / "removal_policy" / "removal_policy.json").read_text())
    assert all({"kind", "klass", "decision", "reason"} <= set(d) for d in policy["decisions"])
    assert all(d["klass"] in ("known_dynamic", "known_static", "unknown") for d in policy["decisions"] if d["kind"] != "inventory_box_actor")
    lidar = manifest["stages"]["lidar"]
    assert lidar["removal_policy"]["version"] == "policy-1.0" and lidar["removal_policy"]["config"]["unknown_policy"] == "persistence_keep"
    assert lidar["removal"]["removed_union"] == lidar["dynamic_removed"] and "removed_by_semantic_clusters" in lidar["removal"]
    assert lidar["static_removal_source"].startswith("removal_policy/")
    assert manifest["stages"]["ground"]["removal"]["removed_union"] == manifest["stages"]["ground"]["dynamic_removed"]
    # masks for every camera view, compact and portable
    mask_manifest = json.loads((prepared / "masks" / "manifest.json").read_text())
    assert mask_manifest["version"] == 1 and mask_manifest["stats"]["views"] == len(meta["frames"])
    for frame in meta["frames"]:
        masks = load_view_masks(prepared, frame["rgb_path"])
        assert masks is not None and masks["static_exclude"].shape == (frame["height"], frame["width"])
        assert not (masks["actor_supervise"] & ~masks["static_exclude"]).any()          # supervise pixels are always excluded from static
        assert set(masks["actors"]) <= set(physical)
    text = (prepared / "masks" / "manifest.json").read_text() + json.dumps(manifest["identity"]) + (prepared / "physical_actors" / "provenance.json").read_text()
    assert str(tmp_path) not in text                                                  # no absolute paths in portable artifacts
    # identity participation
    settings = manifest["identity"]["settings"]
    assert settings["actor_representation"] == "physical" and settings["unknown_policy"] == "persistence_keep"
    assert settings["physical_layer"]["association"]["version"] == "v2.0" and settings["physical_layer"]["removal_policy"]["version"] == "policy-1.0"
    assert settings["physical_layer"]["masks"]["version"] == 1 and settings["physical_layer"]["actors"]["version"] == "handoff-1.0"


def test_dynamic_synthetic_actor_becomes_one_physical_actor_with_masks(tmp_path: Path) -> None:
    from splatpilot.datasets.kitscenes.preprocessing.masks import load_view_masks

    raw, prepared = _prepare(tmp_path, "build")
    manifest = json.loads((prepared / "preparation_manifest.json").read_text())
    stage = manifest["stages"]["physical_actors"]
    # the synthetic vehicle (64 points, anchor quality) moves 2 m per frame for 6 frames and is seen by two cameras: one dynamic actor
    assert stage["dynamic_actors"] == 1 and stage["duplicate_fragments"] == 0
    physical = json.loads((prepared / "physical_actor_annotations.json").read_text())
    (actor,) = physical.values()
    assert len(actor["frame_annotations"]["frame_idx"]) == 6
    meta = json.loads((prepared / "meta_data.json").read_text())
    supervised_views = sum(load_view_masks(prepared, f["rgb_path"])["actor_supervise"].any() for f in meta["frames"])
    excluded_views = sum(load_view_masks(prepared, f["rgb_path"])["static_exclude"].any() for f in meta["frames"])
    assert excluded_views >= supervised_views > 0
    lidar = manifest["stages"]["lidar"]["removal_policy"]["decisions_by_class"]
    assert any(k.startswith("measured_cluster|known_dynamic|remove") for k in lidar)


def test_identity_and_representation_switches(tmp_path: Path) -> None:
    raw, prepared = _prepare(tmp_path, "build")
    manifest = json.loads((prepared / "preparation_manifest.json").read_text())
    _, prepared_hist = _prepare(tmp_path, "build_hist", actor_representation="historical")
    manifest_hist = json.loads((prepared_hist / "preparation_manifest.json").read_text())
    meta_hist = json.loads((prepared_hist / "meta_data.json").read_text())
    historical = json.loads((prepared_hist / "actor_annotations.json").read_text())
    assert meta_hist["actor_representation"] == "historical" and set(meta_hist["verts"]) == {str(a["id"]) for a in historical.values()}
    assert manifest_hist["identity"] != manifest["identity"]
    _, prepared_keep = _prepare(tmp_path, "build_keep", unknown_policy="keep_all")
    manifest_keep = json.loads((prepared_keep / "preparation_manifest.json").read_text())
    assert manifest_keep["identity"] != manifest["identity"]
    assert manifest_keep["stages"]["lidar"]["removal_policy"]["config"]["unknown_policy"] == "keep_all"
    with pytest.raises(ValueError, match="actor representation"):
        _prepare(tmp_path, "build_bad", actor_representation="bogus")
