"""Hardening tests: LiDAR extrinsics, timestamps, SeamSeg validation, resolver, PCA provenance, inventory."""

from splatpilot.configs import DEFAULT_TRAINING_CONFIG
import json
from pathlib import Path

import numpy as np
import pytest

from splatpilot.build import SceneBuilder, StageDecision
from splatpilot.datasets.kitscenes.preprocessing import PreparationSettings, load_raw_scene, prepare_scene
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.box3d import continuous_yaws, estimate_box, principal_yaw
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.compare import _diff
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.config import Box3DConfig, InventoryConfig, SelectionConfig
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.geometry import rotation_z
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.instances import load_detections, mask_to_rle
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.inventory import INTERPOLATED, MEASURED, annotate_candidates, export_removal_boxes, removal_boxes
from splatpilot.datasets.kitscenes.preprocessing.raw import load_raw_scene as _load_raw, parse_scene_id, resolve_sequence_dir

from . import kitscenes_synthetic as synth
from .test_builder import FakeBackend, FakeDataset

SETTINGS = PreparationSettings(downsample=synth.DOWNSAMPLE, lidar_total=400, ground_total=400, allow_unverified_segmenter_revision=True)


def _prepare(tmp_path: Path, raw_root: Path, tag: str, *, actor_mode="extract"):
    build = tmp_path / tag / "intermediate"
    return prepare_scene(
        load_raw_scene(raw_root, synth.SCENE_ID), prepared=build / "prepared_scene", staging=build / "prepared_scene.staging",
        actor_mode=actor_mode, segmenter_factory=synth.FakeSegmenter, settings=SETTINGS, log=lambda _: None,
    )


# ------------------------------------------------------------ non-identity LiDAR extrinsic
def test_non_identity_lidar_extrinsic_yields_identical_products(tmp_path: Path) -> None:
    pytest.importorskip("plyfile")
    from plyfile import PlyData

    T = np.eye(4)
    T[:3, :3] = rotation_z(0.7) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
    T[:3, 3] = [0.8, -0.3, 1.9]
    identity_root = synth.write_raw_scene(tmp_path / "raw_identity")
    rotated_root = synth.write_raw_scene(tmp_path / "raw_rotated", lidar_to_base=T)
    for root in (identity_root, rotated_root):
        synth.write_seamseg_instances(root)
    raw_id, raw_rot = load_raw_scene(identity_root, synth.SCENE_ID), load_raw_scene(rotated_root, synth.SCENE_ID)
    np.testing.assert_allclose(raw_rot.lidar_to_base(), T)
    np.testing.assert_allclose(raw_rot.lidar_points_base(0), raw_id.lidar_points_base(0), atol=1e-4)
    a = _prepare(tmp_path, identity_root, "a")
    b = _prepare(tmp_path, rotated_root, "b")
    assert a.valid and b.valid
    for name in ("points3d.ply", "ground_points3d.ply"):
        va, vb = PlyData.read(str(a.root / name))["vertex"], PlyData.read(str(b.root / name))["vertex"]
        assert va.count == vb.count
        for axis in ("x", "y", "z"):
            np.testing.assert_allclose(np.asarray(va[axis]), np.asarray(vb[axis]), atol=1e-3)
    obs_a = json.loads((a.root / "actor_extraction" / "car_3d_observations.json").read_text())
    obs_b = json.loads((b.root / "actor_extraction" / "car_3d_observations.json").read_text())
    assert len(obs_a) == len(obs_b) == 4
    for x, y in zip(obs_a, obs_b):
        assert x["mask_points"] == y["mask_points"] and x["cluster_points"] == y["cluster_points"]
        np.testing.assert_allclose(x["center_base"], y["center_base"], atol=1e-3)
        np.testing.assert_allclose(x["center_base"], synth.ACTOR_BASE_CENTER, atol=1.5)  # cluster centre near the actor
    ma = json.loads((a.root / "preparation_manifest.json").read_text())["stages"]["lidar"]
    mb = json.loads((b.root / "preparation_manifest.json").read_text())["stages"]["lidar"]
    assert ma["dynamic_removed"] == mb["dynamic_removed"] and "static_removal_boxes.json" in ma["static_removal_source"]


# ------------------------------------------------------------ timestamps and frame ranges
def test_timestamp_and_frame_range_validation(tmp_path: Path) -> None:
    root = synth.write_raw_scene(tmp_path / "raw")
    sequence = root / synth.SEQUENCE_ID
    raw = load_raw_scene(root, synth.SCENE_ID)
    assert raw.reference_timestamps is not None and len(raw.reference_timestamps) == 3
    with pytest.raises(ValueError, match="only has frames 0..2"):
        load_raw_scene(root, f"{synth.SEQUENCE_ID}_f000_999")
    reference = sequence / "timestamp.reference.txt"
    original = reference.read_text()
    reference.write_text(original.replace("100.1000", "100.1050"))
    with pytest.raises(RuntimeError, match="differ by more than"):
        load_raw_scene(root, synth.SCENE_ID)
    reference.write_text(original.replace("100.1000", "100.2500"))
    with pytest.raises(RuntimeError, match="not strictly increasing"):
        load_raw_scene(root, synth.SCENE_ID)
    reference.write_text("100.0000\n100.1000\n")
    with pytest.raises(RuntimeError, match="has 2 frames but poses.txt has 3"):
        load_raw_scene(root, synth.SCENE_ID)
    reference.write_text(original)
    poses = sequence / "poses.txt"
    lines = poses.read_text().splitlines()  # lines[0] is the header comment
    assert lines[3].startswith("100.200000")
    poses.write_text("\n".join(lines[:3] + [lines[3].replace("100.200000", "100.050000")]) + "\n")
    with pytest.raises(RuntimeError, match="not strictly increasing"):
        load_raw_scene(root, synth.SCENE_ID)
    poses.write_text("\n".join(lines[:3] + [lines[3].replace("100.200000", "nan")]) + "\n")
    with pytest.raises(RuntimeError, match="[Nn]on-finite"):
        load_raw_scene(root, synth.SCENE_ID)
    poses.write_text("\n".join(lines) + "\n")
    reference.unlink()
    with pytest.raises(FileNotFoundError, match="timestamp.reference.txt is required"):
        load_raw_scene(root, synth.SCENE_ID)
    compat = load_raw_scene(root, synth.SCENE_ID, require_reference_timeline=False)
    assert compat.reference_timestamps is None
    from splatpilot.datasets.kitscenes.preprocessing import preparation_identity

    with pytest.raises(RuntimeError, match="reference timeline is required"):
        preparation_identity(compat, SETTINGS, actor_mode="none")
    identity = preparation_identity(compat, PreparationSettings(require_reference_timeline=False), actor_mode="none")
    assert identity["raw_fingerprint"]["timestamps_sha256"] is None


def test_official_layout_and_ambiguous_split_rejected(tmp_path: Path) -> None:
    root = tmp_path / "KITScenes"
    synth.write_raw_scene(root / "data" / "train")
    selection = parse_scene_id(synth.SCENE_ID)
    assert resolve_sequence_dir(root, selection) == root / "data" / "train" / synth.SEQUENCE_ID
    synth.write_raw_scene(root / "data" / "val")
    with pytest.raises(RuntimeError, match="ambiguous"):
        resolve_sequence_dir(root, selection)
    assert _load_raw(root / "data" / "val", synth.SCENE_ID).root == root / "data" / "val" / synth.SEQUENCE_ID


# ------------------------------------------------------------ SeamSeg validation
def _seamseg_file(tmp_path: Path, instances, *, size=(6, 9), rel_path="0000000000.jpg") -> Path:
    seq = tmp_path / "seq"
    folder = seq / "processed" / "seamseg_instances" / "camera_ring_front"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "0000000000.json").write_text(json.dumps({"image_info": {"rel_path": rel_path, "original_size": list(size)}, "instances": instances}))
    return seq


def test_seamseg_validation_rejects_malformed_inputs(tmp_path: Path) -> None:
    mask = np.zeros((6, 9), dtype=bool)
    mask[1:3, 2:5] = True
    good = {"id": 0, "class": 58, "objectness": 0.9, "bbox": [2, 1, 5, 3], "mask_rle": mask_to_rle(mask)}
    seq = _seamseg_file(tmp_path, [good])
    assert len(load_detections(seq, "camera_ring_front", 0, class_id=58, expected_size=(6, 9))) == 1
    cases = {
        "duplicate instance id": [good, dict(good)],
        "non-finite": [dict(good, bbox=[2, 1, float("nan"), 3])],
        "outside the": [dict(good, bbox=[2, 1, 50, 3])],
        "zero or negative area": [dict(good, bbox=[4, 1, 2, 3])],
        "zero or negative area ": [dict(good, bbox=[2, 1, 2, 3])],   # zero width
        "zero or negative area  ": [dict(good, bbox=[2, 1, 5, 1])],  # zero height
        "runs cover": [dict(good, mask_rle=mask_to_rle(np.zeros((5, 9), dtype=bool)))],
        # a malformed NON-car instance must still fail the file (structural validation precedes class filtering)
        "non-finite ": [good, dict(good, **{"id": 1, "class": 48, "bbox": [2, 1, float("inf"), 3]})],
        "runs cover ": [good, dict(good, **{"id": 2, "class": 48, "mask_rle": mask_to_rle(np.zeros((6, 8), dtype=bool))})],
    }
    for message, instances in cases.items():
        _seamseg_file(tmp_path, instances)
        with pytest.raises(ValueError, match=message.strip()):
            load_detections(seq, "camera_ring_front", 0, class_id=58)
    _seamseg_file(tmp_path, [good], size=(6, 10))
    with pytest.raises(ValueError, match="does not match the camera resolution"):
        load_detections(seq, "camera_ring_front", 0, class_id=58, expected_size=(6, 9))
    for bad_path, message in {
        "notes.txt": "image file", "/abs/0000000000.jpg": "relative", "../../0000000000.jpg": "parent",
        "foo/../../../0000000000.jpg": "parent", "camera_ring_rear/0000000000.jpg": "names camera",
        "a/b/0000000000.jpg": "hierarchy", "frame.jpg": "10-digit", "": "non-empty",
    }.items():
        _seamseg_file(tmp_path, [good], rel_path=bad_path)
        with pytest.raises(ValueError, match=message):
            load_detections(seq, "camera_ring_front", 0, class_id=58)
    _seamseg_file(tmp_path, [good], rel_path="camera_ring_front/0000000000.jpg")
    assert len(load_detections(seq, "camera_ring_front", 0, class_id=58)) == 1
    from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.instances import validate_frame_offsets

    assert validate_frame_offsets({("camera_ring_front", 0): 1235, ("camera_ring_rear", 1): 1236}) == 1235
    with pytest.raises(ValueError, match="one clip offset"):
        validate_frame_offsets({("camera_ring_front", 0): 1235, ("camera_ring_rear", 1): 1240})
    # a duplicated id of another class is still rejected (ids are per frame)
    _seamseg_file(tmp_path, [good, dict(good, **{"class": 48})])
    with pytest.raises(ValueError, match="duplicate"):
        load_detections(seq, "camera_ring_front", 0, class_id=58)


# ------------------------------------------------------------ deterministic orientation
def test_principal_yaw_is_sign_invariant_and_continuous() -> None:
    rng = np.random.default_rng(5)
    local = np.column_stack([rng.uniform(-2, 2, 500), rng.uniform(-0.8, 0.8, 500)])
    for yaw in (0.3, 2.0, -1.0, 3.0):
        xy = (rotation_z(yaw)[:2, :2] @ local.T).T
        estimated = principal_yaw(xy)
        assert 0.0 <= estimated < np.pi
        assert abs((estimated - yaw + np.pi / 2) % np.pi - np.pi / 2) < 0.05
        assert principal_yaw(xy[::-1]) == pytest.approx(estimated)  # point order does not matter
        assert principal_yaw(-xy) == pytest.approx(estimated)       # mirrored cloud, same axis
    box = estimate_box(np.column_stack([local, np.zeros(500)]), Box3DConfig())
    assert 0.0 <= box.yaw < np.pi
    unwrapped = continuous_yaws([3.1, 0.05, 3.05, 0.1], period=np.pi)
    assert np.all(np.abs(np.diff(unwrapped)) < np.pi / 2)


# ------------------------------------------------------------ inventory, interpolation, provenance
def _cand(frames, xs, plausible=True, segments=(0,)):
    obs = [{"frame": f, "camera": "camera_ring_front", "seamseg_id": 0, "class": 58, "score": 1.0, "bbox": [0, 0, 1, 1],
            "mask_points": 30, "cluster_points": 20, "cluster_depth_median": 10.0, "center_base": [x, 0, 0],
            "center_world0": [x, 0.0, 0.0], "size": [4.0, 1.8, 1.5], "yaw_base": 0.1, "yaw_world0": 0.1, "plausible": plausible}
           for f, x in zip(frames, xs)]
    plaus = [o["size"] for o in obs if o["plausible"]]
    return {"component_segments": list(segments), "camera": ["camera_ring_front"], "first_frame": frames[0], "last_frame": frames[-1],
            "n_obs": len(obs), "n_plausible": len(plaus), "displacement_m": abs(xs[-1] - xs[0]),
            "path_length_m": float(np.abs(np.diff(xs)).sum()), "stable_size": [4.0, 1.8, 1.5] if plaus else None,
            "ready_for_poc": bool(plaus) and len(obs) >= 7 and abs(xs[-1] - xs[0]) >= 1.0, "observations": obs, "poc_actor_id": None}


def test_inventory_separates_static_removal_from_training_and_interpolates_gaps() -> None:
    moving = _cand(list(range(10)), [1.2 * f for f in range(10)])
    stopped = _cand(list(range(8)), [0.02 * f for f in range(8)])          # parked: inventory only
    slow = _cand(list(range(8)), [0.3 * f for f in range(8)], segments=(9,))  # ready, but 2.1 m < 5 m
    gappy = _cand([0, 1, 2, 7, 8, 9], [0, 1, 2, 7, 8, 9], segments=(3,))  # internal gap 3..6
    short = _cand([0, 1], [0, 1])                                       # too little evidence
    ghost = _cand(list(range(5)), list(range(5)), plausible=False)      # never car-sized
    candidates = [moving, stopped, gappy, short, ghost, slow]
    annotate_candidates(candidates, InventoryConfig(), SelectionConfig())
    assert [c["actor_inventory"] for c in candidates] == [True, True, True, False, False, True]
    assert [c["rejection_reason"] for c in candidates] == [None, None, None, "too_few_observations", "no_plausible_box", None]
    assert [c["training_ready"] for c in candidates] == [True, False, False, False, False, False]
    assert stopped["training_rejection_reason"] == "not_ready_for_poc"  # displacement 0.14 m < 1 m
    assert slow["training_rejection_reason"] == "displacement_below_training_threshold"
    assert gappy["training_rejection_reason"] == "not_ready_for_poc"  # 6 observations, inventory only
    assert short["training_rejection_reason"] == "not_in_inventory"

    boxes = removal_boxes(gappy, InventoryConfig(max_interpolation_gap=10))
    frames = [(b.frame, b.provenance) for b in boxes]
    assert [f for f, p in frames if p == MEASURED] == [0, 1, 2, 7, 8, 9]
    assert [f for f, p in frames if p == INTERPOLATED] == [3, 4, 5, 6]
    interpolated = {b.frame: b for b in boxes if b.provenance == INTERPOLATED}
    np.testing.assert_allclose(interpolated[5].center_world0, [5.0, 0.0, 0.0])
    assert interpolated[5].yaw_world0 == pytest.approx(0.1) and interpolated[5].size.tolist() == [4.0, 1.8, 1.5]
    assert all(b.provenance == MEASURED for b in removal_boxes(gappy, InventoryConfig(max_interpolation_gap=2)))
    assert all(b.provenance == MEASURED for b in removal_boxes(gappy, InventoryConfig(interpolate_gaps=False)))
    # yaw interpolation crosses the pi wrap without a half-turn jump
    wrap = _cand([0, 3], [0.0, 3.0])
    wrap["observations"][0]["yaw_world0"], wrap["observations"][1]["yaw_world0"] = 3.1, 0.05
    yaws = [b.yaw_world0 for b in removal_boxes(wrap, InventoryConfig()) if b.provenance == INTERPOLATED]
    assert all(abs((y - 3.1 + np.pi / 2) % np.pi - np.pi / 2) < 0.2 for y in yaws)

    removal = export_removal_boxes(candidates, np.eye(4), InventoryConfig())
    assert list(removal) == ["0", "1", "2", "3"] and removal["2"]["frame_annotations"]["provenance"].count(INTERPOLATED) == 4
    assert removal["1"]["training_ready"] is False and removal["0"]["training_ready"] is True


def test_comparator_treats_yaw_modulo_pi_and_reports_other_fields() -> None:
    problems: list[str] = []
    _diff({"yaw_base": 0.5 + np.pi, "size": [1.0, 2.0, 3.0]}, {"yaw_base": 0.5, "size": [1.0, 2.0, 3.0]}, "obs", problems)
    assert problems == []
    _diff({"yaw_base": 0.5 + np.pi / 2, "size": [1.0, 2.0, 3.1]}, {"yaw_base": 0.5, "size": [1.0, 2.0, 3.0]}, "obs", problems)
    assert len(problems) == 2


# ------------------------------------------------------------ PCA provenance in the builder
def _production_builder(tmp_path: Path):
    """Real KITScenesAdapter on the synthetic raw scene (fake segmenter), FakeBackend for training."""
    from splatpilot.datasets.kitscenes.adapter import KITScenesAdapter

    raw_root = synth.write_raw_scene(tmp_path / "raw")
    synth.write_seamseg_instances(raw_root)

    class SmallImagePCA(KITScenesAdapter):
        """Production preparation; only the PCA maths is replaced because the plugin masks are full-resolution."""

        def build_ego_assets(self, scene_path: Path, output_path: Path) -> Path:
            output_path.mkdir(parents=True, exist_ok=True)
            (output_path / "valid").write_text(str(scene_path))
            return output_path

        def validate_ego_assets(self, output_path: Path) -> None:
            if not (output_path / "valid").exists():
                raise FileNotFoundError(output_path)

    adapter = SmallImagePCA(raw_root, settings=SETTINGS, segmenter_factory=lambda device: synth.FakeSegmenter())
    defaults = DEFAULT_TRAINING_CONFIG
    builder = SceneBuilder(dataset=adapter, backend=FakeBackend(), build_root=tmp_path / "builds", defaults_path=defaults)
    return builder, tmp_path / "builds" / "kitscenes" / synth.SCENE_ID


def test_pca_generation_provenance_with_production_manifests(tmp_path: Path) -> None:
    pytest.importorskip("plyfile")
    from splatpilot.datasets.kitscenes.preprocessing import prepared_generation_id

    builder, build = _production_builder(tmp_path)
    prepared = build / "intermediate" / "prepared_scene"
    # PREPARE generation A -> PCA A
    builder.build(synth.SCENE_ID, until="pca")
    generation_a = prepared_generation_id(prepared)
    assert generation_a and len(generation_a) == 32
    provenance = json.loads((build / "intermediate" / "ego" / "pca" / "pca_provenance.json").read_text())
    assert provenance["prepare_generation_id"] == generation_a
    # normal rerun: same generation, PCA SKIP
    decisions = {a.stage: a.decision for a in builder.plan(synth.SCENE_ID).actions}
    assert decisions["prepare"] is StageDecision.SKIP and decisions["pca"] is StageDecision.SKIP
    assert prepared_generation_id(prepared) == generation_a
    # force PREPARE with identical inputs, stop right after it -> generation B, identical logical identity
    builder.build(synth.SCENE_ID, force_stages=frozenset({"prepare"}), until="prepare")
    generation_b = prepared_generation_id(prepared)
    manifest = json.loads((prepared / "preparation_manifest.json").read_text())
    retired = [json.loads((p / "preparation_manifest.json").read_text()) for p in prepared.parent.glob("prepared_scene.replaced-*")]
    assert generation_b != generation_a and retired and retired[0]["identity"] == manifest["identity"]
    # new invocation must regenerate PCA
    plan = builder.plan(synth.SCENE_ID)
    decisions = {a.stage: a.decision for a in plan.actions}
    assert decisions["prepare"] is StageDecision.SKIP and decisions["pca"] is StageDecision.RUN
    assert "different preparation generation" in next(a.reason for a in plan.actions if a.stage == "pca")
    builder.build(synth.SCENE_ID, until="pca")
    assert json.loads((build / "intermediate" / "ego" / "pca" / "pca_provenance.json").read_text())["prepare_generation_id"] == generation_b
    assert {a.stage: a.decision for a in builder.plan(synth.SCENE_ID).actions}["pca"] is StageDecision.SKIP


def test_changed_semantic_revision_invalidates_preparation(tmp_path: Path) -> None:
    pytest.importorskip("plyfile")
    from splatpilot.datasets.kitscenes.preprocessing import preparation_identity, preparation_status

    raw_root = synth.write_raw_scene(tmp_path / "raw")
    raw = load_raw_scene(raw_root, synth.SCENE_ID)
    report = _prepare(tmp_path, raw_root, "rev", actor_mode="none")
    staging = report.root.parent / "prepared_scene.staging"
    same = preparation_identity(raw, SETTINGS, actor_mode="none")
    assert preparation_status(report.root, staging, expected_identity=same).complete
    changed = preparation_identity(raw, PreparationSettings(downsample=synth.DOWNSAMPLE, lidar_total=400, ground_total=400, semantic_model_revision="0000000000000000000000000000000000000000", allow_unverified_segmenter_revision=True), actor_mode="none")
    assert preparation_identity(raw, PreparationSettings(downsample=synth.DOWNSAMPLE, lidar_total=400, ground_total=400), actor_mode="none") == same  # bypass flag is not part of the identity
    assert preparation_status(report.root, staging, expected_identity=changed).state == "invalid"
    manifest = json.loads((report.root / "preparation_manifest.json").read_text())
    assert manifest["identity"]["semantic_model_revision"] == SETTINGS.semantic_model_revision
    assert manifest["stages"]["semantics"]["model_revision"] == SETTINGS.semantic_model_revision
    with pytest.raises(ValueError, match="pin an immutable model revision"):
        preparation_identity(raw, PreparationSettings(semantic_model_revision=""), actor_mode="none")


def test_force_prepare_is_blocked_while_checkpoints_depend_on_it(tmp_path: Path) -> None:
    import torch

    scene_id = "scene"
    source = tmp_path / "source" / scene_id
    source.mkdir(parents=True)
    masks = tmp_path / "masks"
    masks.mkdir()
    defaults = DEFAULT_TRAINING_CONFIG
    builder = SceneBuilder(dataset=FakeDataset(source, masks), backend=FakeBackend(), build_root=tmp_path / "builds", defaults_path=defaults)
    build = tmp_path / "builds" / "kitscenes" / scene_id
    builder.build(scene_id, until="pca")
    ground = build / "checkpoints" / "ground"
    ground.mkdir(parents=True, exist_ok=True)
    torch.save(({}, 30_000), ground / "ground_chkpnt30000.pth")
    plan = builder.plan(scene_id, force_stages=frozenset({"prepare"}))
    assert {a.stage: a.decision for a in plan.actions}["prepare"] is StageDecision.BLOCKED


# ------------------------------------------------------------ orientation ambiguity and diagnostics
def test_orientation_ambiguity_flag_and_coverage_diagnostics() -> None:
    rng = np.random.default_rng(11)
    elongated = np.column_stack([rng.uniform(-2, 2, 400), rng.uniform(-0.5, 0.5, 400), rng.uniform(-0.5, 0.5, 400)])
    isotropic = np.column_stack([rng.uniform(-1, 1, 400), rng.uniform(-1, 1, 400), rng.uniform(-0.5, 0.5, 400)])
    assert not estimate_box(elongated, Box3DConfig()).orientation_ambiguous
    box = estimate_box(isotropic, Box3DConfig())
    assert box.orientation_ambiguous and box.axis_ratio > 0.8
    from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.diagnostics import compare_dynamic_masks, project_boxes_to_mask

    calibration = {"T_to_reference": np.block([[synth.R_CAM_TO_BASE, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]).tolist(),
                   "intrinsics": {"focal_length": 100.0, "principal_point_u": 100.0, "principal_point_v": 60.0}}
    T_obj_world = np.eye(4)
    T_obj_world[:3, 3] = [10.0, 0.0, 0.0]
    coverage = project_boxes_to_mask([(T_obj_world, np.array([4.0, 2.0, 1.5]))], T_world_to_base=np.eye(4), camera_calibration=calibration, image_hw=(120, 200))
    assert coverage.any() and coverage[60, 100]
    behind = np.eye(4)
    behind[:3, 3] = [-10.0, 0.0, 0.0]
    assert not project_boxes_to_mask([(behind, np.array([4.0, 2.0, 1.5]))], T_world_to_base=np.eye(4), camera_calibration=calibration, image_hw=(120, 200)).any()
    dynamic = np.zeros((120, 200), dtype=bool)
    dynamic[50:70, 90:110] = True
    scores = compare_dynamic_masks(coverage, dynamic)
    assert scores["recall"] > 0.9 and 0 < scores["precision"] < 1 and scores["excess"] > 0


# ------------------------------------------------------------ portability, revision enforcement, SeamSeg source policy
def test_pca_provenance_is_portable_and_asset_scan_detects_paths(tmp_path: Path) -> None:
    pytest.importorskip("plyfile")
    from splatpilot.assets.package import scan_asset_for_paths

    builder, build = _production_builder(tmp_path)
    builder.build(synth.SCENE_ID, until="pca")
    pca_dir = build / "intermediate" / "ego" / "pca"
    provenance = json.loads((pca_dir / "pca_provenance.json").read_text())
    assert provenance["dataset"] == "kitscenes" and provenance["scene_id"] == synth.SCENE_ID and provenance["frame_range"] == [0, 1]
    assert provenance["prepare_generation_id"] and provenance["preparation_identity_sha256"] and len(provenance["ego_masks"]) == 6
    assert "prepared_scene" not in provenance
    text = (pca_dir / "pca_provenance.json").read_text()
    assert str(tmp_path) not in text and str(Path.home()) not in text
    assert scan_asset_for_paths(pca_dir, [tmp_path, Path.home(), build]) == []
    leaking = tmp_path / "asset"
    leaking.mkdir()
    (leaking / "cfg.yaml").write_text(f"source_path: {tmp_path}/raw\n")
    (leaking / "notes.txt").write_text("nothing here")
    (leaking / "manifest.json").write_text(json.dumps({"path": str(Path.home() / "checkouts" / "upstream")}))
    findings = scan_asset_for_paths(leaking, [tmp_path / "raw", Path.home() / "checkouts" / "upstream", "/x"])
    assert len(findings) == 2 and all(":" in f for f in findings)


def test_segmenter_revision_mismatch_is_rejected_without_bypass(tmp_path: Path) -> None:
    pytest.importorskip("plyfile")
    raw_root = synth.write_raw_scene(tmp_path / "raw")
    strict = PreparationSettings(downsample=synth.DOWNSAMPLE, lidar_total=400, ground_total=400)
    build = tmp_path / "strict" / "intermediate"
    with pytest.raises(RuntimeError, match="pinned to"):
        prepare_scene(
            load_raw_scene(raw_root, synth.SCENE_ID), prepared=build / "prepared_scene", staging=build / "prepared_scene.staging",
            actor_mode="none", segmenter_factory=synth.FakeSegmenter, settings=strict, log=lambda _: None,
        )

    class PinnedFake(synth.FakeSegmenter):
        model_revision = strict.semantic_model_revision

    report = prepare_scene(
        load_raw_scene(raw_root, synth.SCENE_ID), prepared=build / "prepared_scene", staging=build / "prepared_scene.staging",
        actor_mode="none", segmenter_factory=PinnedFake, settings=strict, log=lambda _: None,
    )
    assert report.valid
    manifest = json.loads((report.root / "preparation_manifest.json").read_text())
    assert manifest["stages"]["semantics"]["loaded_revision"] == strict.semantic_model_revision
    retired_names = [p.name for p in report.root.parent.glob("prepared_scene.replaced-*")]
    assert retired_names == []


def test_seamseg_source_policy_never_mixes_sources(tmp_path: Path) -> None:
    from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.instances import (
        SOURCE_DATASET_SUPPLIED, SOURCE_GENERATED, SeamSegGenerationUnavailable, resolve_seamseg_source,
    )

    raw_root = synth.write_raw_scene(tmp_path / "raw")
    synth.write_seamseg_instances(raw_root)
    sequence = raw_root / synth.SEQUENCE_ID
    cameras, frames = synth.SEAMSEG_CAMERAS, (0, 1)
    dataset_dir, source = resolve_seamseg_source(sequence, None, cameras, frames, mode="auto")
    assert source == SOURCE_DATASET_SUPPLIED and dataset_dir == sequence / "processed" / "seamseg_instances"
    assert resolve_seamseg_source(sequence, None, cameras, frames, mode="existing")[1] == SOURCE_DATASET_SUPPLIED
    with pytest.raises(SeamSegGenerationUnavailable, match="no generator is available"):
        resolve_seamseg_source(sequence, None, cameras, frames, mode="generate")
    # a generated set is used only when complete, with proven provenance, and only from the build tree
    build = tmp_path / "build"
    generated = build / "preprocessing" / "seamseg_instances"
    synth.write_generated_seamseg_set(generated, cameras, (0,))
    with pytest.raises(SeamSegGenerationUnavailable):
        resolve_seamseg_source(sequence, build, cameras, frames, mode="generate")  # frame 1 missing -> never mixed
    synth.write_generated_seamseg_set(generated, cameras, frames)
    assert resolve_seamseg_source(sequence, build, cameras, frames, mode="generate") == (generated, SOURCE_GENERATED)
    # dataset files missing for one selected frame: existing fails, auto refuses to fall back partially
    (sequence / "processed" / "seamseg_instances" / cameras[1] / "0000000001.json").unlink()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        resolve_seamseg_source(sequence, None, cameras, frames, mode="existing")
    with pytest.raises(SeamSegGenerationUnavailable):
        resolve_seamseg_source(sequence, None, cameras, frames, mode="auto")
    assert resolve_seamseg_source(sequence, build, cameras, frames, mode="auto") == (generated, SOURCE_GENERATED)
    with pytest.raises(ValueError, match="unknown SeamSeg source mode"):
        resolve_seamseg_source(sequence, None, cameras, frames, mode="maybe")
