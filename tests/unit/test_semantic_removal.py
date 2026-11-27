"""Six-camera SegFormer vehicle-cluster removal evidence (removal-only layer)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tests.unit import kitscenes_synthetic as synth
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.config import (
    ClusterConfig, LidarAssociationConfig, SemanticRemovalConfig, StaticRemovalConfig,
)
from splatpilot.datasets.kitscenes.preprocessing.removal import BREAKDOWN_KEYS, dynamic_removal_mask, empty_breakdown
from splatpilot.datasets.kitscenes.preprocessing.semantic_removal import (
    SEGFORMER_VEHICLE_CLUSTER, SEMANTIC_EVIDENCE_DIRNAME, iter_semantic_clusters, load_semantic_evidence,
    semantic_cluster_rows_by_frame, semantic_clusters_for_scan, write_semantic_evidence,
)


def _entry(width=100, height=100, focal=100.0):
    K = np.eye(4)
    K[0, 0] = K[1, 1] = focal
    K[0, 2], K[1, 2] = width / 2, height / 2
    return {"rgb_path": "images/front_camera/0000000000.jpg", "camtoworld": np.eye(4).tolist(), "intrinsics": K.tolist(),
            "width": width, "height": height}


def _points_on_pixels(us, vs, depth, entry):
    K = np.asarray(entry["intrinsics"])
    x = (np.asarray(us) - K[0, 2]) / K[0, 0] * depth
    y = (np.asarray(vs) - K[1, 2]) / K[1, 1] * depth
    return np.stack([x, y, np.full(len(us), depth, dtype=float)], axis=1)


def test_nearest_cluster_per_component_rejects_background_and_records_provenance() -> None:
    entry = _entry()
    semantic = np.zeros((100, 100), np.uint8)
    semantic[40:60, 40:60] = 13          # car component
    semantic[45:50, 45:50] = 14          # a truck-labelled patch inside the same component
    semantic[70:80, 10:20] = 15          # bus component without any LiDAR return
    grid = np.array([(u, v) for u in range(41, 59, 2) for v in range(41, 59, 2)])
    near = _points_on_pixels(grid[:, 0], grid[:, 1], 10.0, entry)      # the vehicle surface (81 points)
    far = _points_on_pixels(grid[:, 0], grid[:, 1], 30.0, entry)       # background behind it (81 points)
    noise = _points_on_pixels([50, 52, 54], [50, 52, 54], 20.0, entry)  # too sparse to be a cluster
    xyz = np.concatenate([far, near, noise])
    clusters = semantic_clusters_for_scan(7, xyz, [entry], lambda e: semantic, SemanticRemovalConfig(), LidarAssociationConfig(), ClusterConfig())
    assert len(clusters) == 1
    record = clusters[0]
    assert record.provenance == SEGFORMER_VEHICLE_CLUSTER and record.frame == 7 and record.camera == "front_camera"
    assert set(record.semantic_classes) == {13, 14} and record.component_pixels == 400
    assert len(record.hit_row_indices) == 81 + 81 + 3 and record.n_points == 81 and record.n_clusters == 2
    assert set(record.lidar_row_indices.tolist()) == set(range(81, 162))   # the near cluster only
    assert record.depth_min == record.depth_max == pytest.approx(10.0) and record.rejected_depth_median == pytest.approx(30.0)
    # keeping every cluster is the explicit non-default alternative
    both = semantic_clusters_for_scan(7, xyz, [entry], lambda e: semantic, SemanticRemovalConfig(nearest_cluster_only=False), LidarAssociationConfig(), ClusterConfig())
    assert both[0].n_points == 162
    # classes outside the configured set are ignored entirely
    none = semantic_clusters_for_scan(7, xyz, [entry], lambda e: semantic, SemanticRemovalConfig(vehicle_classes=(15,)), LidarAssociationConfig(), ClusterConfig())
    assert none == []


def test_semantic_evidence_round_trip(tmp_path: Path) -> None:
    entry = _entry()
    semantic = np.zeros((100, 100), np.uint8)
    semantic[40:60, 40:60] = 13
    grid = np.array([(u, v) for u in range(41, 59, 2) for v in range(41, 59, 2)])
    xyz = _points_on_pixels(grid[:, 0], grid[:, 1], 10.0, entry)
    clusters = semantic_clusters_for_scan(3, xyz, [entry], lambda e: semantic, SemanticRemovalConfig(), LidarAssociationConfig(), ClusterConfig())
    index = write_semantic_evidence(tmp_path / SEMANTIC_EVIDENCE_DIRNAME, clusters, {"semantic_cluster_frames": 1}, lidar_to_base_identity=True)
    loaded, arrays = load_semantic_evidence(tmp_path / SEMANTIC_EVIDENCE_DIRNAME)
    assert loaded["provenance"] == SEGFORMER_VEHICLE_CLUSTER and loaded["clusters"] == 1 and loaded["points"] == 81 == index["points"]
    assert loaded["summary"] == {"semantic_cluster_frames": 1}
    rows = semantic_cluster_rows_by_frame(tmp_path / SEMANTIC_EVIDENCE_DIRNAME)
    assert list(rows) == [3] and rows[3].tolist() == list(range(81))
    (record, hits, cluster_rows), = list(iter_semantic_clusters(tmp_path / SEMANTIC_EVIDENCE_DIRNAME))
    assert record["component_id"] >= 1 and len(hits) == 81 and len(cluster_rows) == 81 and record["semantic_classes"] == {"13": 400}


def test_dynamic_removal_mask_with_semantic_rows() -> None:
    xyz = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0]])
    T = np.eye(4); T[0, 3] = 2.0
    boxes = [(T, np.array([1.2, 1.0, 1.0]), "measured")]
    removed, breakdown = dynamic_removal_mask(xyz, boxes, np.array([0, 1]), np.array([1, 2, 5]))
    assert removed.tolist() == [True, True, True, False, False, True]
    assert breakdown["removed_by_semantic_clusters"] == 3 and breakdown["removed_only_semantic_clusters"] == 1
    assert breakdown["overlap_semantic_measured_clusters"] == 1 and breakdown["overlap_semantic_measured_boxes"] == 1
    assert breakdown["removed_only_clusters"] == 1 and breakdown["removed_only_measured_boxes"] == 0
    assert set(breakdown) == set(BREAKDOWN_KEYS) == set(empty_breakdown())
    with pytest.raises(ValueError, match="semantic-cluster rows out of range"):
        dynamic_removal_mask(xyz, [], None, np.array([6]))
    # omitting the layer reproduces the previous three-layer behaviour
    removed_old, breakdown_old = dynamic_removal_mask(xyz, boxes, np.array([0, 1]))
    assert removed_old.tolist() == [True, True, True, False, False, False] and breakdown_old["removed_by_semantic_clusters"] == 0


def _actor_digests(prepared: Path) -> dict[str, str]:
    """Digests of every actor-extraction product; ``actor_selection.json`` is compared without its echoed config."""
    files = [prepared / "actor_annotations.json", *sorted((prepared / "actor_extraction").glob("*.json")), (prepared / "actor_extraction" / "measured_clusters.npz")]
    digests = {}
    for f in files:
        if not f.is_file():
            continue
        payload = f.read_bytes()
        if f.name == "actor_selection.json":
            data = json.loads(payload)
            data.pop("config", None)  # echoes ActorExtractionConfig, which differs by construction between the two runs
            payload = json.dumps(data, sort_keys=True).encode()
        digests[str(f.relative_to(prepared))] = hashlib.sha256(payload).hexdigest()
    return digests


def test_preparation_applies_semantic_layer_and_preserves_actor_outputs(tmp_path: Path) -> None:
    pytest.importorskip("plyfile")
    from splatpilot.datasets.kitscenes.preprocessing import PreparationSettings, STAGES, load_raw_scene, prepare_scene
    from splatpilot.datasets.kitscenes.preprocessing.actor_extraction import ActorExtractionConfig

    raw_root = synth.write_raw_scene(tmp_path / "raw")
    synth.write_seamseg_instances(raw_root)
    raw = load_raw_scene(raw_root, synth.SCENE_ID)
    common = dict(downsample=synth.DOWNSAMPLE, lidar_total=400, ground_total=400, allow_unverified_segmenter_revision=True)

    build = tmp_path / "build"
    report = prepare_scene(raw, prepared=build / "prepared_scene", staging=build / "staging", actor_mode="extract",
                           segmenter_factory=synth.FakeVehicleSegmenter, settings=PreparationSettings(**common), log=lambda _: None)
    assert report.valid
    prepared = build / "prepared_scene"
    manifest = json.loads((prepared / "preparation_manifest.json").read_text())
    assert tuple(manifest["stages"]) == STAGES and "removal_evidence" in manifest["stages"]
    evidence = manifest["stages"]["removal_evidence"]
    assert evidence["semantic_cluster_source"].endswith("segformer_vehicle_clusters.json") and evidence["semantic_cluster_points"] > 0
    assert evidence["semantic_vehicle_classes"] == [13, 14, 15] and evidence["semantic_cluster_frames"] == len(raw.frame_indices)
    index, _ = load_semantic_evidence(prepared / SEMANTIC_EVIDENCE_DIRNAME)
    assert index["clusters"] == evidence["semantic_cluster_records"] and all(r["provenance"] == SEGFORMER_VEHICLE_CLUSTER for r in index["records"])
    lidar = manifest["stages"]["lidar"]
    # the motion-aware policy decides which evidence rows are removed; the manifest records both the evidence and the plan
    assert 0 < lidar["semantic_cluster_points"] <= evidence["semantic_cluster_points"]
    assert lidar["semantic_cluster_points"] == lidar["removal_policy"]["semantic_rows_removed"]
    assert lidar["removal"]["removed_by_semantic_clusters"] > 0 and lidar["removal"]["removed_union"] == lidar["dynamic_removed"]
    assert lidar["removal"]["removed_union"] >= lidar["removal"]["removed_by_semantic_clusters"]
    assert manifest["stages"]["ground"]["removal"]["removed_by_semantic_clusters"] == lidar["removal"]["removed_by_semantic_clusters"]
    for frame, rows in semantic_cluster_rows_by_frame(prepared / SEMANTIC_EVIDENCE_DIRNAME).items():
        assert rows.max() < len(raw.lidar_points_base(frame))

    # the layer never touches the actor extraction: identical outputs with the layer disabled
    disabled = PreparationSettings(**common, actor_extraction=ActorExtractionConfig(static_removal=StaticRemovalConfig(segformer_vehicle_clusters=False)))
    build2 = tmp_path / "build2"
    prepare_scene(raw, prepared=build2 / "prepared_scene", staging=build2 / "staging", actor_mode="extract",
                  segmenter_factory=synth.FakeVehicleSegmenter, settings=disabled, log=lambda _: None)
    prepared2 = build2 / "prepared_scene"
    manifest2 = json.loads((prepared2 / "preparation_manifest.json").read_text())
    assert manifest2["stages"]["removal_evidence"] .get("semantic_cluster_source") == "none"
    assert manifest2["stages"]["lidar"]["semantic_cluster_source"] == "none" and manifest2["stages"]["lidar"]["removal"]["removed_by_semantic_clusters"] == 0
    assert not (prepared2 / SEMANTIC_EVIDENCE_DIRNAME).exists()
    assert _actor_digests(prepared) == _actor_digests(prepared2)
    assert json.loads((prepared / "meta_data.json").read_text())["verts"] == json.loads((prepared2 / "meta_data.json").read_text())["verts"]
    assert manifest["identity"] != manifest2["identity"]  # the layer is part of the preparation identity
    assert manifest2["stages"]["lidar"]["removal"]["removed_by_clusters"] == lidar["removal"]["removed_by_clusters"]
    assert manifest2["stages"]["lidar"]["removal"]["removed_union"] <= lidar["removal"]["removed_union"]

    # explicitly static scenes never build the layer
    build3 = tmp_path / "build3"
    prepare_scene(raw, prepared=build3 / "prepared_scene", staging=build3 / "staging", actor_mode="none",
                  segmenter_factory=synth.FakeVehicleSegmenter, settings=PreparationSettings(**common), log=lambda _: None)
    manifest3 = json.loads((build3 / "prepared_scene" / "preparation_manifest.json").read_text())
    assert manifest3["stages"]["removal_evidence"]["semantic_cluster_source"] == "none" and manifest3["stages"]["lidar"]["dynamic_removed"] == 0
