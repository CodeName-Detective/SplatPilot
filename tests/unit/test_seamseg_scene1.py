"""Scene 1 check of the ported SeamSeg producer against the dataset-supplied predictions.

Requires the raw sample scene and the user-supplied ``seamseg_r50_vistas``
weights (CC BY-NC-SA 4.0), located through environment variables::

    KITSCENES_RAW_ROOT=<raw root containing c34c778f-ad8c-0aa9-7e1a-c86a73f887c7>
    SPLATPILOT_SEAMSEG_WEIGHTS=<seamseg_r50_vistas.zip or seamseg_r50_vistas.tar>

Skipped otherwise.  The historical predictions cannot be reproduced bit-exactly
(different PyTorch/cuDNN/Pillow generations than the 2019 producer), so this
test asserts the validated envelope: same image geometry, the same detections
up to score noise, and structurally valid output files.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from splatpilot.datasets.kitscenes.preprocessing import load_raw_scene  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.instances import load_frame_instances, rle_to_mask  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.seamseg import (  # noqa: E402
    SeamSegInference, export_frame, load_seamseg_weights, resolve_weights_path,
)

SCENE_ID = "c34c778f-ad8c-0aa9-7e1a-c86a73f887c7_f000_049"


@pytest.fixture(scope="module")
def scene1_engine():
    raw_root = os.environ.get("KITSCENES_RAW_ROOT")
    weights_path = resolve_weights_path(None)
    if not raw_root or weights_path is None or not weights_path.is_file():
        pytest.skip("KITSCENES_RAW_ROOT and SPLATPILOT_SEAMSEG_WEIGHTS are required for the SeamSeg Scene 1 check")
    try:
        raw = load_raw_scene(raw_root, SCENE_ID)
    except FileNotFoundError:
        pytest.skip("raw Scene 1 sample is not available")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    engine = SeamSegInference(load_seamseg_weights(weights_path), device=device)
    return raw, engine


@pytest.mark.parametrize("camera", ["camera_ring_front", "camera_ring_rear"])
def test_port_reproduces_dataset_predictions_within_score_noise(scene1_engine, tmp_path: Path, camera: str) -> None:
    from PIL import Image

    raw, engine = scene1_engine
    frame = 0
    with Image.open(raw.image_path(camera, frame)) as image:
        prediction = engine.predict(image.convert("RGB"))
    payload = export_frame(prediction, rel_path=f"{frame:010d}.jpg", num_stuff=28, paste_masks=engine.paste_masks)
    historical = json.loads((raw.root / "processed" / "seamseg_instances" / camera / f"{frame:010d}.json").read_text())
    assert payload["image_info"]["original_size"] == historical["image_info"]["original_size"]
    assert payload["image_info"]["batch_size"] == historical["image_info"]["batch_size"] == [1920, 2961]
    generated, reference = payload["instances"], historical["instances"]
    assert [i["id"] for i in generated] == list(range(len(generated)))
    assert all(a["objectness"] >= b["objectness"] for a, b in zip(generated, generated[1:]))
    assert min(i["objectness"] for i in generated) > 0.5
    # every confident historical car has a generated car within a pixel-scale envelope
    height, width = historical["image_info"]["original_size"]
    confident = [i for i in reference if i["class"] == 58 and i["objectness"] >= 0.8]
    cars = [i for i in generated if i["class"] == 58]
    assert len(cars) >= 0.9 * sum(i["class"] == 58 for i in reference)
    for item in confident:
        box = np.array(item["bbox"])
        distances = [np.abs(np.array(c["bbox"]) - box).max() for c in cars]
        j = int(np.argmin(distances))
        assert distances[j] < 8.0, (item["objectness"], distances[j])
        assert abs(cars[j]["objectness"] - item["objectness"]) < 0.15
        a, b = rle_to_mask(item["mask_rle"], height, width), rle_to_mask(cars[j]["mask_rle"], height, width)
        assert (a & b).sum() / max(1, (a | b).sum()) > 0.85
    # the generated file satisfies the dataset loader contract
    target = tmp_path / camera / f"{frame:010d}.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(payload))
    loaded = load_frame_instances(tmp_path, camera, frame, class_id=58, expected_size=(height, width), instances_root=tmp_path)
    assert loaded.instance_count == len(generated) and len(loaded.detections) == len(cars)
