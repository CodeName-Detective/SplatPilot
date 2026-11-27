"""Unit tests of the ported SeamSeg inference path (no weights, no GPU required)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.instances import (  # noqa: E402
    GENERATION_MANIFEST_NAME, SEAMSEG_GENERATOR, SEAMSEG_PRODUCER, SOURCE_DATASET_SUPPLIED, SOURCE_GENERATED,
    SeamSegGenerationUnavailable, generation_manifest_matches, generation_requirements, load_frame_instances,
    resolve_seamseg_source, rle_to_mask, seamseg_source_plan, validate_generated_set,
)
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.config import ActorExtractionConfig  # noqa: E402

from . import kitscenes_synthetic as synth  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.seamseg import PINNED_UPSTREAM, PRODUCER_VERSION  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.seamseg.abn import ABN  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.seamseg.export import export_frame, scale_boxes_to_original  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.seamseg.inference import (  # noqa: E402
    EXPECTED_SNAPSHOT_CONFIG, RawPrediction, SeamSegInference, SeamSegInferenceConfig, preprocess_image,
)
from splatpilot.datasets.kitscenes.preprocessing.seamseg.model import PanopticNet  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.seamseg.ops import (  # noqa: E402
    invert_roi_bbx, ious, nms, roi_sampling, shift_boxes,
)


# ----------------------------------------------------------------------------- operators
def _reference_roi_sampling(x: np.ndarray, bbx: np.ndarray, idx: np.ndarray, roi_size, padding: str) -> np.ndarray:
    """Literal transcription of the upstream CPU kernel (roi_sampling_cpu.cpp + roi_sampling.h)."""
    K = bbx.shape[0]
    C, H, W = x.shape[1:]
    rh, rw = roi_size
    out = np.zeros((K, C, rh, rw), dtype=np.float32)

    def get(plane, i, j):
        if padding == "zero":
            return plane[i, j] if 0 <= i < H and 0 <= j < W else np.float32(0)
        return plane[min(max(i, 0), H - 1), min(max(j, 0), W - 1)]

    for n in range(K):
        i0, j0, i1, j1 = (np.float32(v) for v in bbx[n])
        for c in range(C):
            plane = x[idx[n], c]
            for i_roi in range(rh):
                y = np.float32((np.float32(i_roi) + np.float32(0.5)) / np.float32(rh) * (i1 - i0) + i0)
                for j_roi in range(rw):
                    xx = np.float32((np.float32(j_roi) + np.float32(0.5)) / np.float32(rw) * (j1 - j0) + j0)
                    il = int(math.floor(y - 0.5)); jl = int(math.floor(xx - 0.5))
                    dy = np.float32(y - (il + 0.5)); dx = np.float32(xx - (jl + 0.5))
                    p_ll, p_lh, p_hl, p_hh = get(plane, il, jl), get(plane, il, jl + 1), get(plane, il + 1, jl), get(plane, il + 1, jl + 1)
                    hor_l = (1 - dx) * p_ll + dx * p_lh
                    hor_h = (1 - dx) * p_hl + dx * p_hh
                    out[n, c, i_roi, j_roi] = (1 - dy) * hor_l + dy * hor_h
    return out


@pytest.mark.parametrize("padding", ["border", "zero"])
def test_roi_sampling_matches_upstream_kernel_semantics(padding: str) -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 3, 9, 11)).astype(np.float32)
    bbx = np.array([[1.25, 0.5, 6.75, 9.0], [-2.0, -1.0, 4.0, 5.5], [3.0, 4.0, 12.0, 15.0], [0.0, 0.0, 9.0, 11.0]], dtype=np.float32)
    idx = np.array([0, 1, 1, 0])
    expected = _reference_roi_sampling(x, bbx, idx, (4, 5), padding)
    got = roi_sampling(torch.from_numpy(x), torch.from_numpy(bbx), torch.from_numpy(idx), (4, 5), padding=padding).numpy()
    np.testing.assert_allclose(got, expected, rtol=0, atol=2e-6)


def test_roi_sampling_identity_box_reproduces_pixels() -> None:
    x = torch.arange(2 * 4 * 6, dtype=torch.float32).view(1, 2, 4, 6)
    bbx = torch.tensor([[0.0, 0.0, 4.0, 6.0]])
    out = roi_sampling(x, bbx, torch.zeros(1, dtype=torch.long), (4, 6))
    assert torch.equal(out[0], x[0])


def _reference_nms(boxes: np.ndarray, scores: np.ndarray, threshold: float, n_max: int) -> list[int]:
    order = list(np.argsort(-scores, kind="stable"))
    keep: list[int] = []
    while order and (n_max <= 0 or len(keep) < n_max):
        i = order.pop(0)
        keep.append(i)
        remaining = []
        for j in order:
            tl = np.maximum(boxes[i, :2], boxes[j, :2]); br = np.minimum(boxes[i, 2:], boxes[j, 2:])
            inter = np.prod(np.maximum(br - tl, 0))
            a_i = np.prod(np.maximum(boxes[i, 2:] - boxes[i, :2], 0)); a_j = np.prod(np.maximum(boxes[j, 2:] - boxes[j, :2], 0))
            if not (inter / (a_i + a_j - inter) >= threshold):
                remaining.append(j)
        order = remaining
    return keep


def test_nms_matches_greedy_reference_with_inclusive_threshold() -> None:
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = int(rng.integers(1, 40))
        tl = rng.uniform(0, 50, (n, 2)); size = rng.uniform(1, 30, (n, 2))
        boxes = np.concatenate([tl, tl + size], 1).astype(np.float32)
        scores = rng.uniform(0, 1, n).astype(np.float32)
        for threshold, n_max in ((0.5, -1), (0.7, 5), (0.3, 1)):
            expected = _reference_nms(boxes, scores, threshold, n_max)
            got = nms(torch.from_numpy(boxes), torch.from_numpy(scores), threshold, n_max).tolist()
            assert got == expected
    # exact equality counts as a conflict (>= threshold), unlike torchvision's strict comparison
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]])
    assert nms(boxes, torch.tensor([0.9, 0.8]), 1.0, -1).tolist() == [0]


def test_shift_boxes_decodes_faster_rcnn_deltas_and_clips_scale() -> None:
    bbx = torch.tensor([[10.0, 20.0, 30.0, 60.0]])
    shift = torch.tensor([[0.5, -0.25, math.log(2.0), 100.0]])
    out = shift_boxes(bbx, shift)
    # centre (20, 40) + (20 * 0.5, 40 * -0.25) = (30, 30); h 20*2 = 40; w 40 * exp(log(1000/16)) = 2500
    np.testing.assert_allclose(out.numpy(), [[10.0, 30.0 - 1250.0, 50.0, 30.0 + 1250.0]], atol=1e-3)
    assert ious(bbx, bbx).item() == pytest.approx(1.0)
    inv = invert_roi_bbx(torch.tensor([[2.0, 4.0, 6.0, 12.0]]), (28, 28), (100, 200))
    # sampling the inverse box at the full image size maps the ROI onto [2, 6) x [4, 12)
    np.testing.assert_allclose(inv.numpy(), [[-28 * 2 / 4, -28 * 4 / 8, 28 * 98 / 4, 28 * 196 / 8]])


# ---------------------------------------------------------------------------- normalization
def test_abn_uses_absolute_weight_plus_eps_like_inplace_abn() -> None:
    abn = ABN(3, activation="identity").eval()
    with torch.no_grad():
        abn.weight.copy_(torch.tensor([-0.5, 2.0, 0.0]))
        abn.bias.copy_(torch.tensor([0.1, -0.2, 0.3]))
        abn.running_mean.copy_(torch.tensor([1.0, -1.0, 0.5]))
        abn.running_var.copy_(torch.tensor([4.0, 0.25, 1.0]))
    x = torch.tensor([[[[3.0]], [[0.0]], [[2.5]]]])
    y = abn(x)[0, :, 0, 0]
    expected = [(0.5 + 1e-5) * (3.0 - 1.0) / math.sqrt(4.0 + 1e-5) + 0.1, (2.0 + 1e-5) * (0.0 + 1.0) / math.sqrt(0.25 + 1e-5) - 0.2, 1e-5 * 2.0 + 0.3]
    np.testing.assert_allclose(y.numpy(), expected, rtol=1e-6)
    leaky = ABN(1).eval()
    assert leaky(torch.full((1, 1, 1, 1), -2.0)).item() == pytest.approx(-0.02 - 1e-5 * 2.0 * 0 - 0.02 * 0, abs=1e-3)


# ----------------------------------------------------------------------------- architecture
RECOVERED_INVENTORY = {
    "body": {"backbone.mod1.conv1.weight": (64, 3, 7, 7), "backbone.mod5.block3.convs.conv3.weight": (2048, 512, 1, 1),
             "backbone.mod3.block1.proj_conv.weight": (512, 256, 1, 1), "fpn.lateral.3.conv.weight": (256, 2048, 1, 1),
             "fpn.output.0.conv.weight": (256, 256, 3, 3), "fpn.extra.0.conv.weight": (256, 2048, 3, 3), "fpn.extra.1.conv.weight": (256, 256, 3, 3)},
    "rpn_head": {"conv1.weight": (256, 256, 3, 3), "conv_obj.weight": (5, 256, 1, 1), "conv_bbx.weight": (20, 256, 1, 1)},
    "roi_head": {"fc.fc1.weight": (1024, 12544), "roi_cls.weight": (38, 1024), "roi_bbx.weight": (148, 1024),
                 "conv.conv_up.weight": (256, 256, 2, 2), "roi_msk.weight": (37, 256, 1, 1)},
    "sem_head": {"output.0.conv1_dil.weight": (128, 256, 3, 3), "output.3.bn1.weight": (384,), "conv_sem.weight": (65, 512, 1, 1)},
}
RECOVERED_KEY_COUNTS = {"body": 315, "rpn_head": 9, "roi_head": 41, "sem_head": 50}


def _panoptic_net() -> PanopticNet:
    cfg = SeamSegInferenceConfig()
    return PanopticNet(
        num_stuff=cfg.num_stuff, num_thing=cfg.num_thing, fpn_out_channels=cfg.fpn_out_channels, extra_scales=cfg.fpn_extra_scales,
        num_anchors=len(cfg.rpn_anchor_ratios), roi_size=cfg.roi_size, sem_min_level=cfg.sem_min_level, sem_levels=cfg.sem_levels,
        sem_pooling_size=cfg.sem_pooling_size,
    )


def test_model_parameter_inventory_matches_the_recovered_checkpoint_layout() -> None:
    net = _panoptic_net()
    for module, expected_keys in RECOVERED_INVENTORY.items():
        state = getattr(net, module).state_dict()
        assert len(state) == RECOVERED_KEY_COUNTS[module], module
        for key, shape in expected_keys.items():
            assert tuple(state[key].shape) == shape, (module, key)
        assert not any("num_batches_tracked" in k for k in state)
    assert sum(p.numel() for p in net.body.parameters()) == pytest.approx(32.2e6, rel=0.02)
    assert sum(p.numel() for p in net.roi_head.parameters()) == pytest.approx(16.7e6, rel=0.02)


def test_sem_head_dilation_and_sem_config_are_the_upstream_defaults() -> None:
    net = _panoptic_net()
    assert net.sem_head.output[0].conv1_dil.dilation == (6, 6) and net.sem_head.output[0].conv1_dil.padding == (6, 6)
    assert EXPECTED_SNAPSHOT_CONFIG["roi"]["fpn_levels"] == "4" and EXPECTED_SNAPSHOT_CONFIG["rpn"]["fpn_levels"] == "6"
    assert SeamSegInferenceConfig().num_stuff + SeamSegInferenceConfig().num_thing == SEAMSEG_PRODUCER["category_count"]


class _FakeWeights:
    kind = "snapshot"
    snapshot_sha256 = "0" * 64
    archive_sha256 = None
    training_meta: dict = {}

    def __init__(self) -> None:
        net = _panoptic_net()
        torch.manual_seed(0)
        self.state_dict = {}
        for module in ("body", "rpn_head", "roi_head", "sem_head"):
            state = getattr(net, module).state_dict()
            self.state_dict[module] = {k: torch.randn_like(v) * 0.05 if v.dim() > 1 else torch.rand_like(v) + 0.5 for k, v in state.items()}

    def provenance(self) -> dict:
        return {"kind": self.kind, "snapshot_sha256": self.snapshot_sha256}


def test_end_to_end_forward_on_a_small_image_with_random_weights() -> None:
    from PIL import Image

    engine = SeamSegInference(_FakeWeights(), device="cpu", config=SeamSegInferenceConfig(shortest_size=64, roi_max_predictions=8))
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 255, (48, 80, 3), dtype=np.uint8))
    prediction = engine.predict(image, semantic=True)
    assert prediction.original_size == (48, 80) and prediction.input_size == (64, 106)
    assert prediction.sem_pred.shape == (64, 106)
    if prediction.bbx_pred is not None:
        assert prediction.bbx_pred.shape[0] <= 8 and prediction.msk_pred.shape[1:] == (28, 28)
        assert prediction.cls_pred.min() >= 0 and prediction.cls_pred.max() < 37
    tensor, size = preprocess_image(image, engine.config)
    assert size == (48, 80) and tensor.shape == (3, 64, 106)


# ---------------------------------------------------------------------------------- export
def _fake_prediction(device="cpu") -> RawPrediction:
    # three detections in a 20x30 input for a 40x60 original image; the middle one is below threshold
    bbx = torch.tensor([[2.0, 3.0, 12.0, 23.0], [0.0, 0.0, 5.0, 5.0], [4.0, 10.0, 16.0, 28.0]], device=device)
    cls = torch.tensor([30, 1, 5], device=device)
    obj = torch.tensor([0.75, 0.4, 0.9], device=device)
    msk = torch.full((3, 28, 28), 3.0, device=device)
    msk[2, :, 14:] = -3.0  # right half of the third instance is background
    return RawPrediction((20, 30), (40, 60), bbx, cls, obj, msk)


def test_export_frame_reproduces_the_historical_json_conventions(tmp_path: Path) -> None:
    engine = SeamSegInference.__new__(SeamSegInference)
    engine.torch = torch
    prediction = _fake_prediction()
    payload = export_frame(prediction, rel_path="0000001235.jpg", num_stuff=28, paste_masks=engine.paste_masks)
    assert payload["image_info"] == {"rel_path": "0000001235.jpg", "original_size": [40, 60], "batch_size": [20, 30]}
    instances = payload["instances"]
    assert [i["id"] for i in instances] == [0, 1]                       # zero-based, objectness-descending
    assert [i["class"] for i in instances] == [5 + 28, 30 + 28]         # thing index + num_stuff (58 == car)
    assert [i["objectness"] for i in instances] == [pytest.approx(0.9), pytest.approx(0.75)]
    assert instances[1]["bbox"] == [pytest.approx(6.0), pytest.approx(4.0), pytest.approx(46.0), pytest.approx(24.0)]  # x0,y0,x1,y1 * 2
    mask = rle_to_mask(instances[0]["mask_rle"], 40, 60)
    ys, xs = np.nonzero(mask)
    assert ys.min() == 8 and ys.max() == 31 and xs.min() == 20 and xs.max() < 38  # left half of [20, 56) in x
    full = rle_to_mask(instances[1]["mask_rle"], 40, 60)
    assert full[4:24, 6:46].all() and full.sum() == 20 * 40
    # the file validates with the dataset loader
    target = tmp_path / "camera_ring_front" / "0000000000.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(payload))
    loaded = load_frame_instances(tmp_path, "camera_ring_front", 0, class_id=58, instances_root=tmp_path)
    assert loaded.instance_count == 2 and [d.local_id for d in loaded.detections] == [1] and loaded.batch_size == (20, 30)
    x0, y0, x1, y1 = scale_boxes_to_original(prediction.bbx_pred, (20, 30), (40, 60))
    assert x0.dtype == torch.float32 and float(y1[0]) == 24.0


def test_export_frame_without_detections_is_an_empty_instance_list() -> None:
    prediction = RawPrediction((20, 30), (40, 60), None, None, None, None)
    payload = export_frame(prediction, rel_path="x.jpg", num_stuff=28, paste_masks=lambda *a: None)
    assert payload["instances"] == [] and payload["image_info"]["batch_size"] == [20, 30]


# ------------------------------------------------------------------------- source policy
def test_generation_requirements_and_source_plan(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("SPLATPILOT_SEAMSEG_WEIGHTS", raising=False)
    missing = generation_requirements(None)
    assert any("not supplied" in m for m in missing)
    assert any("does not exist" in m for m in generation_requirements(tmp_path / "nope.zip"))
    weights = tmp_path / "w.tar"
    weights.write_bytes(b"x")
    assert generation_requirements(weights) == []
    monkeypatch.setenv("SPLATPILOT_SEAMSEG_WEIGHTS", str(weights))
    assert generation_requirements(None) == []
    sequence = tmp_path / "seq"
    cameras, frames = ("camera_ring_front",), (0, 1)
    assert seamseg_source_plan(sequence, cameras, frames, mode="auto") == SOURCE_GENERATED
    assert seamseg_source_plan(sequence, cameras, frames, mode="existing") == SOURCE_DATASET_SUPPLIED
    for frame in frames:
        path = sequence / "processed" / "seamseg_instances" / cameras[0] / f"{frame:010d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    assert seamseg_source_plan(sequence, cameras, frames, mode="auto") == SOURCE_DATASET_SUPPLIED
    assert seamseg_source_plan(sequence, cameras, frames, mode="generate") == SOURCE_GENERATED
    with pytest.raises(ValueError):
        seamseg_source_plan(sequence, cameras, frames, mode="maybe")


def _write_generated_set(target: Path, cameras, frames, *, tamper: str | None = None) -> None:
    synth.write_generated_seamseg_set(target, cameras, frames, tamper=tamper)


def test_validate_generated_set_accepts_only_proven_provenance(tmp_path: Path) -> None:
    cameras, frames = ("camera_ring_front", "camera_ring_rear"), (0, 1)
    _write_generated_set(tmp_path / "ok", cameras, frames)
    manifest = validate_generated_set(tmp_path / "ok", cameras, frames)
    assert manifest["producer_version"] == SEAMSEG_GENERATOR["producer_version"]
    with pytest.raises(ValueError, match="not covered"):
        validate_generated_set(tmp_path / "ok", cameras, (0, 1, 2))
    for tamper, message in (("producer", "different generator"), ("weights", "different generator"), ("file", "does not match the digest")):
        _write_generated_set(tmp_path / tamper, cameras, frames, tamper=tamper)
        with pytest.raises(ValueError, match=message):
            validate_generated_set(tmp_path / tamper, cameras, frames)
    (tmp_path / "ok" / GENERATION_MANIFEST_NAME).unlink()
    with pytest.raises(ValueError, match="no generation_manifest"):
        validate_generated_set(tmp_path / "ok", cameras, frames)
    assert generation_manifest_matches({"producer_version": "x"}, SEAMSEG_GENERATOR) is False


def test_resolve_seamseg_source_runs_the_generator_only_when_needed(tmp_path: Path) -> None:
    sequence = tmp_path / "seq"
    build = tmp_path / "build"
    cameras, frames = ("camera_ring_front", "camera_ring_rear"), (0, 1)
    calls: list[Path] = []

    def generator(target: Path) -> None:
        calls.append(target)
        _write_generated_set(target, cameras, frames)

    with pytest.raises(SeamSegGenerationUnavailable, match="no generator is available"):
        resolve_seamseg_source(sequence, build, cameras, frames, mode="generate")
    directory, source = resolve_seamseg_source(sequence, build, cameras, frames, mode="generate", generator=generator)
    assert source == SOURCE_GENERATED and directory == build / "preprocessing" / "seamseg_instances" and calls == [directory]
    # a complete generated set with proven provenance is reused without calling the generator again
    assert resolve_seamseg_source(sequence, build, cameras, frames, mode="auto", generator=generator)[1] == SOURCE_GENERATED
    assert len(calls) == 1
    # a complete set from another producer is never adopted: regenerated when possible, refused otherwise
    stale = tmp_path / "stale"
    _write_generated_set(stale / "preprocessing" / "seamseg_instances", cameras, frames, tamper="producer")
    with pytest.raises(SeamSegGenerationUnavailable, match="cannot be reused"):
        resolve_seamseg_source(sequence, stale, cameras, frames, mode="generate")
    assert resolve_seamseg_source(sequence, stale, cameras, frames, mode="generate", generator=generator)[1] == SOURCE_GENERATED
    assert len(calls) == 2
    # a complete set without manifest is treated the same way
    bare = tmp_path / "bare"
    for camera in cameras:
        for frame in frames:
            path = bare / "preprocessing" / "seamseg_instances" / camera / f"{frame:010d}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
    with pytest.raises(SeamSegGenerationUnavailable, match="no generation_manifest"):
        resolve_seamseg_source(sequence, bare, cameras, frames, mode="generate")

    def broken(target: Path) -> None:
        (target / cameras[0]).mkdir(parents=True, exist_ok=True)
        (target / cameras[0] / "0000000000.json").write_text("{}")

    with pytest.raises(SeamSegGenerationUnavailable, match="left"):
        resolve_seamseg_source(sequence, tmp_path / "build2", cameras, frames, mode="generate", generator=broken)

    def unattributed(target: Path) -> None:
        _write_generated_set(target, cameras, frames, tamper="producer")

    with pytest.raises(SeamSegGenerationUnavailable, match="failed provenance validation"):
        resolve_seamseg_source(sequence, tmp_path / "build3", cameras, frames, mode="generate", generator=unattributed)


def test_generator_identity_is_pinned_and_portable() -> None:
    assert ActorExtractionConfig().seamseg_source == "existing"  # generation is never an implicit default
    assert SEAMSEG_GENERATOR["status"] == "experimental"
    assert SEAMSEG_GENERATOR["inference"] == json.loads(json.dumps(SeamSegInferenceConfig().to_dict()))
    assert SEAMSEG_GENERATOR["producer_version"] == PRODUCER_VERSION
    assert SEAMSEG_GENERATOR["upstream_commit"] == PINNED_UPSTREAM["commit"] == "74ebe0790ce1fb1e1a7b9a2496f51a64e89b8a98"
    assert SEAMSEG_GENERATOR["weights_sha256"] == SEAMSEG_PRODUCER["checkpoint"]["checkpoint_tar_sha256"]
    assert "BSD" in PINNED_UPSTREAM["source_license"] and "CC BY-NC-SA" in PINNED_UPSTREAM["pretrained_model_license"]
    for value in SEAMSEG_GENERATOR.values():
        assert "/home/" not in str(value) and "/nvme/" not in str(value)


def test_generation_software_record_names_the_selected_device() -> None:
    from splatpilot.datasets.kitscenes.preprocessing.seamseg.generate import _software

    record = _software("cpu")
    assert record["device"] == "cpu" and record["device_name"] is None and record["torch"] == torch.__version__
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        assert _software("cuda:1")["device"] == "cuda:1"
        assert _software("cuda:1")["device_name"] == torch.cuda.get_device_name(1)
