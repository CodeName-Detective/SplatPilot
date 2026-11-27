"""Recorded expectations for the historical Scene 2 clip (not run until the data is fetched again).

Evidence from the earlier OmniRe / S3Gaussian investigation of the raw copy of
sequence ``142f1419-b6f2-4215-4055-6eb161f63043``: it carried
``processed/seamseg_instances/{camera_ring_front,camera_ring_rear}`` with 200
JSON files in total and the same ``{"image_info", "instances"}`` schema as
Scene 1.  That proves SeamSeg data existed for this sequence, not universal
coverage.  This module only checks prerequisites for the selected 50-frame
clip when ``KITSCENES_RAW_ROOT`` provides the sequence; it never runs
extraction and does not use the historical total of 200 as a requirement.
"""

import os
from pathlib import Path

import pytest

from splatpilot.datasets.kitscenes.preprocessing import load_raw_scene, validate_raw_scene
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.config import DEFAULT_CAMERAS
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.instances import instance_path, load_frame_instances

SCENE2_SEQUENCE = "142f1419-b6f2-4215-4055-6eb161f63043"
SCENE2_ID = f"{SCENE2_SEQUENCE}_f000_049"
HISTORICAL_SEAMSEG_DIRECTORIES = ("camera_ring_front", "camera_ring_rear")
HISTORICAL_SEAMSEG_FILE_TOTAL = 200  # evidence only; the selected clip is verified frame by frame


def test_historical_scene2_expectations_are_recorded() -> None:
    assert HISTORICAL_SEAMSEG_DIRECTORIES == DEFAULT_CAMERAS
    assert HISTORICAL_SEAMSEG_FILE_TOTAL == 200


@pytest.fixture(scope="module")
def scene2():
    raw_root = os.environ.get("KITSCENES_RAW_ROOT")
    if not raw_root:
        pytest.skip("KITSCENES_RAW_ROOT is not set")
    try:
        return load_raw_scene(raw_root, SCENE2_ID)
    except FileNotFoundError:
        pytest.skip("Scene 2 raw data is not available")


def test_scene2_prerequisites_for_diagnostic_extraction(scene2) -> None:
    raw = scene2
    validate_raw_scene(raw)
    assert raw.reference_timestamps is not None and len(raw.frame_indices) == 50
    for camera in DEFAULT_CAMERAS:
        assert (raw.root / "processed" / "seamseg_instances" / camera).is_dir(), camera
        resolution = raw.calibration[camera]["resolution"]
        for frame in raw.frame_indices:
            assert instance_path(raw.root, camera, frame).is_file(), (camera, frame)
            loaded = load_frame_instances(raw.root, camera, frame, class_id=None,
                                          expected_size=(int(resolution["height"]), int(resolution["width"])))
            assert loaded.instance_count >= 0
