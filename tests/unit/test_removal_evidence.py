"""Measured-cluster evidence layer: storage round-trip, removal union/breakdown, preparation wiring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.evidence import (
    EVIDENCE_ARRAYS_NAME, EVIDENCE_INDEX_NAME, MEASURED_CLUSTER, DynamicRemovalEvidence, cluster_rows_by_frame, iter_clusters,
    load_evidence, write_evidence,
)
from splatpilot.datasets.kitscenes.preprocessing.removal import BREAKDOWN_KEYS, dynamic_removal_mask, empty_breakdown

from . import kitscenes_synthetic as synth


def _evidence(frame: int, camera: str, seamseg_id: int, rows) -> DynamicRemovalEvidence:
    rows = np.asarray(rows, dtype=np.int64)
    xyz = np.stack([rows, rows * 2, rows * 3], 1).astype(np.float32)
    return DynamicRemovalEvidence(frame, camera, seamseg_id, track_id=7, mask_indices=np.concatenate([rows, rows + 100]),
                                  lidar_row_indices=rows, cluster_base=xyz, cluster_world0=xyz + 1, depth_min=1.0, depth_median=2.0, depth_max=3.0, box_plausible=False)


def test_evidence_round_trip_and_rows_by_frame(tmp_path: Path) -> None:
    clusters = [_evidence(3, "camera_ring_rear", 1, [5, 6, 7]), _evidence(2, "camera_ring_front", 0, [1, 2]), _evidence(3, "camera_ring_front", 4, [7, 9])]
    index = write_evidence(tmp_path, clusters, lidar_to_base_identity=True)
    assert (tmp_path / EVIDENCE_INDEX_NAME).is_file() and (tmp_path / EVIDENCE_ARRAYS_NAME).is_file()
    assert index["clusters"] == 3 and index["points"] == 7 and index["provenance"] == MEASURED_CLUSTER
    assert [r["frame"] for r in index["records"]] == [2, 3, 3]  # sorted by (frame, camera, id)
    loaded_index, arrays = load_evidence(tmp_path)
    assert loaded_index["records"][0]["track_id"] == 7 and arrays["cluster_world0"].shape == (7, 3)
    rows = cluster_rows_by_frame(tmp_path)
    assert rows == {2: np.array([1, 2])} or (rows[2].tolist() == [1, 2] and rows[3].tolist() == [5, 6, 7, 9])  # union, unique, sorted
    records = list(iter_clusters(tmp_path))
    assert len(records) == 3 and records[2][2].tolist() == [5, 6, 7] and records[2][1].tolist() == [5, 6, 7, 105, 106, 107]
    payload = json.loads((tmp_path / EVIDENCE_INDEX_NAME).read_text())
    assert "lidar_row_basis" in payload and payload["records"][0]["box_plausible"] is False
    # a corrupted index is refused
    payload["points"] = 99
    (tmp_path / EVIDENCE_INDEX_NAME).write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="disagree"):
        load_evidence(tmp_path)


def test_dynamic_removal_mask_union_and_breakdown() -> None:
    xyz = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0], [40.0, 0.0, 0.0]])
    box_at = lambda x: (np.array([[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float), np.array([2.0, 2.0, 2.0]))
    boxes = [(*box_at(10.0), "measured"), (*box_at(20.0), "interpolated_for_static_removal"), (*box_at(30.0), "measured")]
    removed, breakdown = dynamic_removal_mask(xyz, boxes, np.array([0, 1]))
    assert removed.tolist() == [True, True, True, True, False]
    assert breakdown["removed_union"] == 4 and breakdown["removed_by_clusters"] == 2
    assert breakdown["removed_by_measured_boxes"] == 2 and breakdown["removed_by_interpolated_boxes"] == 1
    assert breakdown["removed_only_clusters"] == 1 and breakdown["removed_only_measured_boxes"] == 1 and breakdown["removed_only_interpolation"] == 1
    assert breakdown["overlap_clusters_measured_boxes"] == 1 and breakdown["overlap_clusters_interpolation"] == 0
    assert set(breakdown) == set(BREAKDOWN_KEYS) == set(empty_breakdown())
    # without the evidence layer only boxes cut
    removed, breakdown = dynamic_removal_mask(xyz, boxes, None)
    assert removed.tolist() == [False, True, True, True, False] and breakdown["removed_by_clusters"] == 0
    with pytest.raises(ValueError, match="out of range"):
        dynamic_removal_mask(xyz, [], np.array([5]))


def test_extraction_writes_evidence_and_preparation_applies_it(tmp_path: Path) -> None:
    pytest.importorskip("plyfile")
    from splatpilot.datasets.kitscenes.preprocessing import PreparationSettings, load_raw_scene, prepare_scene
    from splatpilot.datasets.kitscenes.preprocessing.actor_extraction import ActorExtractionConfig
    from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.config import StaticRemovalConfig

    raw_root = synth.write_raw_scene(tmp_path / "raw")
    synth.write_seamseg_instances(raw_root)
    raw = load_raw_scene(raw_root, synth.SCENE_ID)
    build = tmp_path / "build"
    settings = PreparationSettings(downsample=synth.DOWNSAMPLE, lidar_total=400, ground_total=400, allow_unverified_segmenter_revision=True)
    report = prepare_scene(raw, prepared=build / "prepared_scene", staging=build / "staging", actor_mode="extract",
                           segmenter_factory=synth.FakeSegmenter, settings=settings, log=lambda _: None)
    assert report.valid
    prepared = build / "prepared_scene"
    index, arrays = load_evidence(prepared / "actor_extraction")
    assert index["clusters"] == 4 and index["points"] > 0  # one accepted cluster per camera and frame
    manifest = json.loads((prepared / "preparation_manifest.json").read_text())
    lidar = manifest["stages"]["lidar"]
    rows = cluster_rows_by_frame(prepared / "actor_extraction")
    assert lidar["measured_cluster_source"].endswith("measured_clusters.json")
    assert lidar["measured_cluster_points"] == sum(len(v) for v in rows.values()) <= index["points"]  # unique rows per frame
    assert lidar["removal"]["removed_union"] == lidar["dynamic_removed"] >= lidar["removal"]["removed_by_clusters"] > 0
    assert manifest["stages"]["ground"]["removal"]["removed_union"] == manifest["stages"]["ground"]["dynamic_removed"]
    static_removal = manifest["identity"]["settings"]["actor_extraction"]["static_removal"]
    assert static_removal["measured_clusters"] is True and static_removal["segformer_vehicle_clusters"] is True
    assert static_removal["semantic"] == {"vehicle_classes": [13, 14, 15], "connectivity": 8, "nearest_cluster_only": True}
    assert manifest["identity"]["settings"]["actor_extraction"]["version"] == "1.5.0"
    # the same clusters are removable by rows only, and every row is inside the scan
    for frame, frame_rows in rows.items():
        assert frame_rows.max() < len(raw.lidar_points_base(frame))
    # disabling the layer keeps the boxes but drops the cluster contribution and changes the identity
    disabled = PreparationSettings(downsample=synth.DOWNSAMPLE, lidar_total=400, ground_total=400, allow_unverified_segmenter_revision=True,
                                   actor_extraction=ActorExtractionConfig(static_removal=StaticRemovalConfig(measured_clusters=False)))
    build2 = tmp_path / "build2"
    prepare_scene(raw, prepared=build2 / "prepared_scene", staging=build2 / "staging", actor_mode="extract",
                  segmenter_factory=synth.FakeSegmenter, settings=disabled, log=lambda _: None)
    lidar2 = json.loads((build2 / "prepared_scene" / "preparation_manifest.json").read_text())["stages"]["lidar"]
    assert lidar2["measured_cluster_source"] == "none" and lidar2["removal"]["removed_by_clusters"] == 0
    assert lidar2["removal"]["removed_by_measured_boxes"] == lidar["removal"]["removed_by_measured_boxes"]
