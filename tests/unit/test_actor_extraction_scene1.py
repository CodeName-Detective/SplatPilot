"""Scene 1 historical regression: reproduce the surviving artifacts stage by stage.

Requires the raw sample scene and the historical artifacts, located through
environment variables so no machine-specific path lives in the repository::

    KITSCENES_RAW_ROOT=<raw root containing c34c778f-ad8c-0aa9-7e1a-c86a73f887c7>
    KITSCENES_SCENE1_ARTIFACTS=<directory with car_tracklets_2d.json ... poc_actor_candidates.json>

Skipped otherwise.  The historical artifacts are never modified.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from splatpilot.datasets.kitscenes.preprocessing import load_raw_scene
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction import ActorExtractionConfig, extract_actors
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.compare import compare_all
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.geometry import rotation_z, transform_point, world0_from_frame
from splatpilot.datasets.kitscenes.preprocessing.actors import validate_actor_annotations

SCENE_ID = "c34c778f-ad8c-0aa9-7e1a-c86a73f887c7_f000_049"
EXPECTED_COUNTS = {
    "tracks_2d": 103, "observations_2d": 1232, "observations_3d": 897, "tracklets": 62, "segments": 110,
    "link_candidates": 25, "mutual_links": 17, "candidates": 99, "ready": 11, "actors": 5,
}
EXPECTED_ACTORS = [(0, 0, 41.458720), (1, 1, 45.482786), (2, 2, 51.613773), (3, 5, 49.353627), (4, 9, 20.145581)]


@pytest.fixture(scope="module")
def scene1():
    raw_root = os.environ.get("KITSCENES_RAW_ROOT")
    artifacts = os.environ.get("KITSCENES_SCENE1_ARTIFACTS")
    if not raw_root or not artifacts or not Path(artifacts).is_dir():
        pytest.skip("KITSCENES_RAW_ROOT and KITSCENES_SCENE1_ARTIFACTS are required for the Scene 1 regression")
    try:
        raw = load_raw_scene(raw_root, SCENE_ID)
    except FileNotFoundError:
        pytest.skip("raw Scene 1 sample is not available")
    return raw, Path(artifacts)


@pytest.fixture(scope="module")
def generated(scene1, tmp_path_factory):
    raw, artifacts = scene1
    output = tmp_path_factory.mktemp("actor_extraction_scene1")
    instances, summary = extract_actors(raw, output, ActorExtractionConfig(), log=lambda _: None)
    return raw, artifacts, output, instances, summary


def test_world0_convention_matches_all_historical_observations(scene1) -> None:
    raw, artifacts = scene1
    observations = json.loads((artifacts / "car_3d_observations.json").read_text())
    assert len(observations) == 897
    T0 = raw.ego_pose(0)
    for o in observations:
        T = world0_from_frame(T0, raw.ego_pose(o["frame"]))
        np.testing.assert_allclose(transform_point(T, o["center_base"]), o["center_world0"], atol=1e-7)
        R = T[:3, :3] @ rotation_z(o["yaw_base"])
        yaw = np.arctan2(R[1, 0], R[0, 0])
        assert abs((yaw - o["yaw_world0"] + np.pi) % (2 * np.pi) - np.pi) < 1e-9


def test_counts_match_historical_regression_targets(generated) -> None:
    _, _, _, _, summary = generated
    assert {key: getattr(summary, key) for key in EXPECTED_COUNTS} == EXPECTED_COUNTS


def test_every_stage_reproduces_the_historical_artifacts(generated) -> None:
    _, artifacts, output, _, _ = generated
    reports = compare_all(output, artifacts)
    failures = [report.summary() + "\n  " + "\n  ".join(report.mismatches[:5]) for report in reports if not report.ok]
    assert not failures, "\n".join(failures)
    generated_candidates = json.loads((output / "poc_actor_candidates.json").read_text())
    reference_candidates = json.loads((artifacts / "poc_actor_candidates.json").read_text())
    assert [c["poc_actor_id"] for c in generated_candidates] == [c["poc_actor_id"] for c in reference_candidates]
    assert [c["component_segments"] for c in generated_candidates] == [c["component_segments"] for c in reference_candidates]


def test_final_five_actors_and_export_contract(generated) -> None:
    raw, _, output, instances, _ = generated
    selection = json.loads((output / "actor_selection.json").read_text())["selected"]
    assert [(s["actor_id"], s["poc_actor_id"]) for s in selection] == [(a, p) for a, p, _ in EXPECTED_ACTORS]
    for record, (_, _, displacement) in zip(selection, EXPECTED_ACTORS):
        assert record["displacement_m"] == pytest.approx(displacement, abs=1e-6)
    validate_actor_annotations(instances)
    assert [len(instances[str(i)]["frame_annotations"]["frame_idx"]) for i in range(5)] == [50, 50, 50, 38, 10]
    # poses are in the raw world frame: undoing T_ego_world[0] gives the world0 centre
    T0 = raw.ego_pose(0)
    candidates = json.loads((output / "poc_actor_candidates.json").read_text())
    first = next(c for c in candidates if c["poc_actor_id"] == 0)
    pose = np.asarray(instances["0"]["frame_annotations"]["obj_to_world"][0])
    np.testing.assert_allclose((np.linalg.inv(T0) @ pose)[:3, 3], first["observations"][0]["center_world0"], atol=1e-9)


def test_seamseg_provenance_is_recorded(generated) -> None:
    _, _, output, _, _ = generated
    source = json.loads((output / "seamseg_source.json").read_text())
    assert source["category"] == {"class": 58, "name": "object--vehicle--car", "vistas_original_id": 55}
    assert source["rel_path_clip_offset"] == 1235 and set(source["sources"]) == {"camera_ring_front", "camera_ring_rear"}
    assert source["source"] == "dataset_supplied"
    assert all(len(v["files"]) == 50 for v in source["sources"].values())
