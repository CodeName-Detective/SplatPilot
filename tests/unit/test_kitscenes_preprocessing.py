import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from splatpilot.datasets.kitscenes.preprocessing import (
    MANIFEST_NAME,
    STAGES,
    PreparationSettings,
    inspect_prepared_scene,
    load_raw_scene,
    parse_scene_id,
    preparation_identity,
    preparation_status,
    prepare_scene,
    validate_raw_scene,
)
from splatpilot.datasets.kitscenes.preprocessing.actors import (
    KITSCENES_FROM_HUGSIM_OBJECT,
    inject_actors,
    load_actor_annotations,
    validate_actor_annotations,
)
from splatpilot.datasets.kitscenes.preprocessing.images import convert_images
from splatpilot.datasets.kitscenes.preprocessing.metadata import (
    read_metadata,
    semantic_path_for,
    validate_semantic_map,
)
from splatpilot.datasets.kitscenes.preprocessing.raw import CAMERAS, load_lidar_xyz, points_in_box
from splatpilot.datasets.kitscenes.preprocessing.semantics import extract_semantics

from . import kitscenes_synthetic as synth

SETTINGS = PreparationSettings(downsample=synth.DOWNSAMPLE, lidar_total=400, ground_total=400, allow_unverified_segmenter_revision=True)


@pytest.fixture
def raw_root(tmp_path: Path) -> Path:
    return synth.write_raw_scene(tmp_path / "raw")


@pytest.fixture
def actors_file(tmp_path: Path) -> Path:
    return synth.write_actor_annotations(tmp_path / "annotations" / "actors.json")


def _prepare(tmp_path: Path, raw_root: Path, actors_file: Path | None, *, actor_mode: str | None = None, **kwargs):
    build = tmp_path / "build" / "intermediate"
    mode = actor_mode or ("annotations" if actors_file is not None else "none")
    return prepare_scene(
        load_raw_scene(raw_root, synth.SCENE_ID),
        prepared=build / "prepared_scene",
        staging=build / "prepared_scene.staging",
        actor_mode=mode,
        actor_annotations=actors_file,
        segmenter_factory=synth.FakeSegmenter,
        settings=SETTINGS,
        log=lambda _: None,
        **kwargs,
    )


# ----------------------------------------------------------------- scene ids
def test_parse_scene_id_selects_inclusive_frame_range() -> None:
    selection = parse_scene_id("c34c778f-ad8c-0aa9-7e1a-c86a73f887c7_f000_049")
    assert selection.sequence_id == "c34c778f-ad8c-0aa9-7e1a-c86a73f887c7"
    assert (selection.start, selection.end) == (0, 49)
    assert selection.frame_indices(220) == tuple(range(50))
    assert parse_scene_id("plain-sequence").frame_indices(3) == (0, 1, 2)
    with pytest.raises(ValueError):
        parse_scene_id("seq_f010_005")
    with pytest.raises(ValueError):
        parse_scene_id("a/b")
    with pytest.raises(ValueError, match="requested frames 10..20"):
        parse_scene_id("seq_f010_020").frame_indices(5)
    with pytest.raises(ValueError, match="only has frames 0..4"):
        parse_scene_id("seq_f000_999").frame_indices(5)  # never truncated to the available count


def test_raw_scene_resolution_and_validation(raw_root: Path) -> None:
    raw = load_raw_scene(raw_root, synth.SCENE_ID)
    assert raw.root == raw_root / synth.SEQUENCE_ID
    assert raw.frame_indices == (0, 1)
    assert raw.start_timestamp == pytest.approx(100.0)
    validate_raw_scene(raw)
    np.testing.assert_allclose(raw.world_to_hugsim()[:3, :3], synth.R_CAM_TO_BASE.T)
    with pytest.raises(FileNotFoundError):
        load_raw_scene(raw_root, "missing-sequence_f000_001")
    (raw.root / "lidar_top" / "0000000001.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="lidar"):
        validate_raw_scene(raw)


def test_lidar_reader_restores_metres_and_drops_sentinels(raw_root: Path) -> None:
    xyz = load_lidar_xyz(raw_root / synth.SEQUENCE_ID / "lidar_top" / "0000000000.parquet")
    assert xyz.dtype == np.float32
    assert not np.any(np.all(xyz == 0, axis=1))
    assert xyz[:, 0].min() == pytest.approx(4.013) and xyz[:, 2].min() == pytest.approx(synth.GROUND_Z)
    inside = points_in_box(xyz.astype(np.float64), synth.actor_world_pose(0), synth.ACTOR_BOX_LWH)
    assert inside.sum() == 72  # 27 actor points plus ground/wall points inside the 0.15 m margin


# ---------------------------------------------------------------- conversion
def test_convert_images_writes_validated_static_metadata(raw_root: Path, tmp_path: Path) -> None:
    raw = load_raw_scene(raw_root, synth.SCENE_ID)
    meta = convert_images(raw, tmp_path / "scene", downsample=synth.DOWNSAMPLE)
    assert meta["camera_model"] == "OPENCV" and meta["verts"] == {}
    assert len(meta["frames"]) == 12
    cameras = [Path(frame["rgb_path"]).parent.name for frame in meta["frames"][:6]]
    assert cameras == [name for name, _ in CAMERAS]
    first = meta["frames"][0]
    assert first["rgb_path"] == "images/front_camera/0000000000.jpg"
    assert (first["width"], first["height"]) == (32, 16)
    np.testing.assert_allclose(np.asarray(first["camtoworld"]), np.eye(4), atol=1e-12)
    np.testing.assert_allclose(np.asarray(first["intrinsics"])[:3, :3], [[16, 0, 16], [0, 16, 8], [0, 0, 1]])
    assert [frame["timestamp"] for frame in meta["frames"][::6]] == pytest.approx([0.0, 0.1])
    import cv2

    assert cv2.imread(str(tmp_path / "scene" / first["rgb_path"])).shape == (16, 32, 3)
    assert json.loads((tmp_path / "scene" / "meta_data.json").read_text())["frames"][6]["dynamics"] == {}


# ----------------------------------------------------------------- semantics
def test_semantic_paths_and_validation(raw_root: Path, tmp_path: Path) -> None:
    raw = load_raw_scene(raw_root, synth.SCENE_ID)
    scene = tmp_path / "scene"
    meta = convert_images(raw, scene, downsample=synth.DOWNSAMPLE)
    assert semantic_path_for(scene, "images/back_camera/0000000003.jpg") == scene / "semantics" / "back_camera" / "0000000003.npy"
    summary = extract_semantics(scene, meta, synth.FakeSegmenter())
    assert (summary.written, summary.skipped) == (12, 0)
    mask = np.load(scene / "semantics" / "front_camera" / "0000000000.npy")
    assert mask.dtype == np.uint8 and mask.shape == (16, 32)
    assert 0 <= int(mask.min()) and int(mask.max()) <= 18
    assert set(np.unique(mask).tolist()) == {0, 2, 10}
    assert summary.distribution()[0] > 0

    again = extract_semantics(scene, meta, synth.FakeSegmenter())
    assert (again.written, again.skipped) == (0, 12)
    corrupt = scene / "semantics" / "left_camera" / "0000000001.npy"
    np.save(corrupt, np.zeros((3, 3), dtype=np.uint8))
    fixed = extract_semantics(scene, meta, synth.FakeSegmenter())
    assert (fixed.written, fixed.skipped, fixed.regenerated) == (1, 11, 1)

    with pytest.raises(ValueError, match="uint8"):
        validate_semantic_map(np.zeros((16, 32), dtype=np.int64), 16, 32)
    with pytest.raises(ValueError, match="shape"):
        validate_semantic_map(np.zeros((16, 31), dtype=np.uint8), 16, 32)
    with pytest.raises(ValueError, match="invalid semantic IDs"):
        validate_semantic_map(np.full((16, 32), 19, dtype=np.uint8), 16, 32)

    class BadSegmenter:
        def __call__(self, image):
            return np.full((image.size[1], image.size[0]), 200, dtype=np.uint8)

    with pytest.raises(ValueError, match="invalid semantic IDs"):
        extract_semantics(scene, meta, BadSegmenter(), overwrite=True)


# -------------------------------------------------------------------- actors
def test_actor_injection_matches_validated_transform(raw_root: Path, actors_file: Path, tmp_path: Path) -> None:
    raw = load_raw_scene(raw_root, synth.SCENE_ID)
    meta = convert_images(raw, tmp_path / "scene", downsample=synth.DOWNSAMPLE)
    summary = inject_actors(meta, raw, load_actor_annotations(actors_file))
    assert (summary.actors_used, summary.actor_observations) == (1, 2)  # frame 2 is outside the selection
    verts = np.asarray(meta["verts"][str(synth.ACTOR_ID)])
    np.testing.assert_allclose(verts[0], [1.0, 2.0, 0.8])  # HUGSIM [width, length, height] / 2
    assert all(str(synth.ACTOR_ID) in frame["dynamics"] for frame in meta["frames"])
    pose = np.asarray(meta["frames"][0]["dynamics"][str(synth.ACTOR_ID)])
    # Independent expectation: first front camera is the HUGSIM origin, so the
    # world->HUGSIM transform is the transpose of the camera rotation.
    expected = np.eye(4)
    expected[:3, :3] = synth.R_CAM_TO_BASE.T
    expected = expected @ synth.actor_world_pose(0) @ KITSCENES_FROM_HUGSIM_OBJECT
    np.testing.assert_allclose(pose, expected, atol=1e-12)
    np.testing.assert_allclose(pose[:3, 3], [-1.0, 1.0, 12.0])  # right, down, forward
    np.testing.assert_allclose(pose[:3, 1], [0.0, 0.0, 1.0])  # HUGSIM actor +Y is forward
    second = np.asarray(meta["frames"][6]["dynamics"][str(synth.ACTOR_ID)])
    np.testing.assert_allclose(second[:3, 3], [-1.0, 1.0, 14.0])


def test_actor_annotation_contract_is_enforced(actors_file: Path) -> None:
    payload = json.loads(actors_file.read_text())
    validate_actor_annotations(payload)
    broken = json.loads(actors_file.read_text())
    broken["0"]["frame_annotations"]["box_size"].pop()
    with pytest.raises(ValueError, match="inconsistent"):
        validate_actor_annotations(broken)
    with pytest.raises(ValueError, match="frame_annotations"):
        validate_actor_annotations({"0": {"id": 1}})
    duplicated = {"a": payload["0"], "b": payload["0"]}
    with pytest.raises(ValueError, match="duplicate"):
        validate_actor_annotations(duplicated)


# ------------------------------------------------------------- full pipeline
def test_prepare_scene_is_idempotent_and_leaves_raw_data_untouched(
    raw_root: Path, actors_file: Path, tmp_path: Path
) -> None:
    pytest.importorskip("plyfile")
    before = synth.tree_digest(raw_root)
    prepared = tmp_path / "build" / "intermediate" / "prepared_scene"
    staging = tmp_path / "build" / "intermediate" / "prepared_scene.staging"
    assert preparation_status(prepared, staging).state == "missing"

    synth.FakeSegmenter.calls = 0
    report = _prepare(tmp_path, raw_root, actors_file)
    assert report.valid and report.root == prepared and not staging.exists()
    assert report.timesteps == 2 and report.frames == 12 and report.actors == (str(synth.ACTOR_ID),)
    assert report.static_points > 0 and report.ground_points > 0
    assert report.front_camera_height == pytest.approx(1.7, abs=1e-6)
    assert synth.tree_digest(raw_root) == before

    for name in ("images", "semantics", "meta_data.json", "points3d.ply", "ground_points3d.ply", "ground_param.pkl", MANIFEST_NAME, "actor_annotations.json"):
        assert (prepared / name).exists(), name
    assert not (prepared / "masks").exists()
    manifest = json.loads((prepared / MANIFEST_NAME).read_text())
    assert manifest["complete"] and tuple(manifest["stages"]) == STAGES
    assert manifest["stages"]["lidar"]["dynamic_removed"] == 144  # 72 points inside the actor box x 2 frames
    assert manifest["stages"]["ground"]["front_camera_height"] == pytest.approx(1.7, abs=1e-6)
    assert manifest["identity"]["settings"]["downsample"] == synth.DOWNSAMPLE
    assert manifest["identity"]["actor_mode"] == "annotations"
    assert manifest["identity"]["settings"]["actor_extraction"]["version"]
    assert manifest["identity"]["raw_fingerprint"]["poses_sha256"]
    with open(prepared / "ground_param.pkl", "rb") as handle:
        poses, height, commands = pickle.load(handle)
    assert np.asarray(poses).shape == (2, 4, 4) and commands == [2, 2]
    meta = read_metadata(prepared)
    assert set(meta["verts"]) == {str(synth.ACTOR_ID)}

    status = preparation_status(prepared, staging)
    assert status.complete and status.completed_stages == STAGES
    calls = synth.FakeSegmenter.calls
    second = _prepare(tmp_path, raw_root, actors_file)
    assert second.valid and synth.FakeSegmenter.calls == calls  # no work repeated
    assert synth.tree_digest(raw_root) == before


def test_prepare_scene_resumes_incomplete_staging_and_blocks_invalid_promoted(
    raw_root: Path, actors_file: Path, tmp_path: Path
) -> None:
    pytest.importorskip("plyfile")
    prepared = tmp_path / "build" / "intermediate" / "prepared_scene"
    staging = tmp_path / "build" / "intermediate" / "prepared_scene.staging"

    class FailingSegmenter(synth.FakeSegmenter):
        def __call__(self, image):
            raise RuntimeError("simulated crash during semantics")

    with pytest.raises(RuntimeError, match="simulated crash"):
        prepare_scene(
            load_raw_scene(raw_root, synth.SCENE_ID), prepared=prepared, staging=staging,
            actor_mode="annotations", actor_annotations=actors_file, segmenter_factory=FailingSegmenter,
            settings=SETTINGS, log=lambda _: None,
        )
    status = preparation_status(prepared, staging)
    assert status.state == "staging" and status.completed_stages == ("images",)
    assert not prepared.exists()

    report = _prepare(tmp_path, raw_root, actors_file)
    assert report.valid and preparation_status(prepared, staging).complete
    manifest = json.loads((prepared / MANIFEST_NAME).read_text())
    assert manifest["stages"]["semantics"]["written"] == 12

    (prepared / "ground_param.pkl").unlink()
    status = preparation_status(prepared, staging)
    assert status.state == "invalid" and "ground_param.pkl" in status.detail
    with pytest.raises(RuntimeError, match="invalid"):
        _prepare(tmp_path, raw_root, actors_file)

    replaced = _prepare(tmp_path, raw_root, actors_file, replace_existing=True)
    assert replaced.valid and preparation_status(prepared, staging).complete
    retired = list(prepared.parent.glob("prepared_scene.replaced-*"))
    assert len(retired) == 1 and not (retired[0] / "ground_param.pkl").exists()


def test_prepare_scene_without_actors_is_explicit(raw_root: Path, tmp_path: Path) -> None:
    pytest.importorskip("plyfile")
    report = _prepare(tmp_path, raw_root, None)
    assert report.valid and report.actors == ()
    manifest = json.loads((report.root / MANIFEST_NAME).read_text())
    assert manifest["identity"]["actor_annotations_sha256"] is None and manifest["identity"]["actor_mode"] == "none"
    assert manifest["stages"]["lidar"]["dynamic_removed"] == 0
    assert inspect_prepared_scene(report.root).valid


def test_prepare_scene_extracts_actors_automatically_and_invalidates_on_input_change(raw_root: Path, tmp_path: Path) -> None:
    pytest.importorskip("plyfile")
    synth.write_seamseg_instances(raw_root)
    prepared = tmp_path / "build" / "intermediate" / "prepared_scene"
    staging = tmp_path / "build" / "intermediate" / "prepared_scene.staging"
    raw = load_raw_scene(raw_root, synth.SCENE_ID)
    report = _prepare(tmp_path, raw_root, None, actor_mode="extract")
    assert report.valid
    manifest = json.loads((prepared / MANIFEST_NAME).read_text())
    assert manifest["identity"]["actor_mode"] == "extract"
    assert manifest["stages"]["actors"]["extraction"]["tracks_2d"] == 2  # one car per ring camera
    assert manifest["stages"]["actors"]["extraction"]["observations_3d"] == 4
    assert manifest["stages"]["actors"]["extraction"]["actors"] == 0  # two frames cannot satisfy n_obs >= 7
    assert set(manifest["identity"]["raw_fingerprint"]["seamseg_sha256"]) == set(synth.SEAMSEG_CAMERAS)
    for name in ("seamseg_source.json", "car_tracklets_2d.json", "car_3d_observations.json", "poc_actor_candidates.json", "actor_selection.json", "instances_info.json", "static_removal_boxes.json"):
        assert (prepared / "actor_extraction" / name).is_file(), name
    source = json.loads((prepared / "actor_extraction" / "seamseg_source.json").read_text())
    assert source["category"]["name"] == "object--vehicle--car" and source["class_id"] == 58 and source["rel_path_clip_offset"] == 1000
    assert set(source["sources"]) == set(synth.SEAMSEG_CAMERAS) and source["producer"]["model"] == "seamseg_r50_vistas"
    assert source["source"] == "dataset_supplied" and source["source_mode"] == "existing"
    assert manifest["generation_id"] and manifest["identity"]["semantic_model_revision"]
    assert manifest["identity"]["seamseg"]["source_mode"] == "existing" and manifest["identity"]["seamseg"]["producer"]["checkpoint"]["state_dict_sha256"]
    assert "generator" not in manifest["identity"]["seamseg"]  # dataset-supplied clips carry no generator identity
    assert json.loads((prepared / "actor_annotations.json").read_text()) == {}

    identity = preparation_identity(raw, SETTINGS, actor_mode="extract")
    assert preparation_status(prepared, staging, expected_identity=identity).complete
    changed = preparation_identity(raw, PreparationSettings(downsample=synth.DOWNSAMPLE, lidar_total=401, ground_total=400, allow_unverified_segmenter_revision=True), actor_mode="extract")
    status = preparation_status(prepared, staging, expected_identity=changed)
    assert status.state == "invalid" and "different raw inputs" in status.detail
    assert preparation_status(prepared, staging, expected_identity=preparation_identity(raw, SETTINGS, actor_mode="none")).state == "invalid"
    # editing a raw input (the SeamSeg file) also invalidates the completed preparation
    seamseg = raw.root / "processed" / "seamseg_instances" / "camera_ring_front" / "0000000000.json"
    seamseg.write_text(seamseg.read_text().replace("0.95", "0.94"))
    assert preparation_status(prepared, staging, expected_identity=preparation_identity(raw, SETTINGS, actor_mode="extract")).state == "invalid"
