"""Model-loading behavior of the SegFormer wrapper without real weights."""

import sys
import types

import pytest

from splatpilot.datasets.kitscenes.preprocessing.semantics import (
    MODEL_NAME,
    MODEL_REVISION,
    SegformerSemanticSegmenter,
    SemanticModelError,
)

CALLS: list[tuple[str, str, str]] = []


def _install_fake_transformers(monkeypatch, *, processor_error=None, num_labels=19, missing_revision=None):
    CALLS.clear()

    class _Processor:
        @classmethod
        def from_pretrained(cls, name, revision=None):
            assert name == MODEL_NAME
            CALLS.append(("processor", name, revision))
            if processor_error is not None:
                raise processor_error
            if missing_revision is not None and revision == missing_revision:
                raise OSError(f"revision {revision} not found")
            return cls()

    class _Config:
        def __init__(self):
            self.num_labels = num_labels
            self.id2label = {i: f"class{i}" for i in range(num_labels)}

    class _Model:
        def __init__(self):
            self.config = _Config()
            self.device = None

        @classmethod
        def from_pretrained(cls, name, revision=None):
            assert name == MODEL_NAME
            CALLS.append(("model", name, revision))
            return cls()

        def eval(self):
            return self

        def to(self, device):
            self.device = device
            return self

    module = types.ModuleType("transformers")
    module.AutoImageProcessor = _Processor
    module.SegformerForSemanticSegmentation = _Model
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    return module


def test_missing_transformers_dependency_is_actionable(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(SemanticModelError, match=r"splatpilot\[kitscenes\]"):
        SegformerSemanticSegmenter(device="cpu")


def test_unavailable_weights_name_the_required_model(monkeypatch) -> None:
    monkeypatch.setenv("HF_HOME", "/nonexistent/hf-home")
    _install_fake_transformers(
        monkeypatch, processor_error=OSError("We couldn't connect to 'https://huggingface.co'")
    )
    with pytest.raises(SemanticModelError) as info:
        SegformerSemanticSegmenter(device="cpu")
    message = str(info.value)
    assert MODEL_NAME in message and MODEL_REVISION in message and "HF_HOME=/nonexistent/hf-home" in message
    assert f"--revision {MODEL_REVISION}" in message


def test_wrong_class_count_is_rejected(monkeypatch) -> None:
    _install_fake_transformers(monkeypatch, num_labels=150)
    with pytest.raises(SemanticModelError, match="Expected 19 Cityscapes classes, got 150"):
        SegformerSemanticSegmenter(device="cpu")


def test_model_is_loaded_from_pretrained_and_moved_to_device(monkeypatch) -> None:
    _install_fake_transformers(monkeypatch)
    segmenter = SegformerSemanticSegmenter(device="cpu")
    assert segmenter.model.device == "cpu"
    assert len(segmenter.id2label) == 19


def test_processor_and_model_use_the_same_pinned_revision(monkeypatch) -> None:
    _install_fake_transformers(monkeypatch)
    segmenter = SegformerSemanticSegmenter(device="cpu")
    assert [(kind, rev) for kind, _, rev in CALLS] == [("processor", MODEL_REVISION), ("model", MODEL_REVISION)]
    assert segmenter.model_revision == MODEL_REVISION
    _install_fake_transformers(monkeypatch)
    custom = SegformerSemanticSegmenter(device="cpu", revision="abc123")
    assert {rev for _, _, rev in CALLS} == {"abc123"} and custom.model_revision == "abc123"
    with pytest.raises(SemanticModelError, match="pinned model revision"):
        SegformerSemanticSegmenter(device="cpu", revision="")


def test_unavailable_pinned_revision_fails_clearly(monkeypatch) -> None:
    _install_fake_transformers(monkeypatch, missing_revision="deadbeef")
    with pytest.raises(SemanticModelError, match="revision deadbeef"):
        SegformerSemanticSegmenter(device="cpu", revision="deadbeef")
