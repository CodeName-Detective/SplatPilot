"""SegFormer Cityscapes semantic extraction (validated ``extract_semantics.py``).

Contract preserved from the reference implementation:

* ``nvidia/segformer-b5-finetuned-cityscapes-1024-1024`` processor and model
  loaded with ``from_pretrained`` (the Hugging Face cache is used when present
  and populated automatically otherwise; ``HF_HOME`` and related standard
  variables are honoured, nothing is hard-coded here);
* exactly 19 Cityscapes classes;
* logits are bilinearly interpolated (``align_corners=False``) back to the
  converted image resolution before ``argmax``;
* the class map is stored as ``uint8`` in ``semantics/<camera>/<frame>.npy``
  with labels ``0..18`` and no remapping.  The trainer performs its own
  truck/bus -> car merge when it loads the maps.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from .metadata import NUM_SEMANTIC_CLASSES, semantic_path_for, validate_semantic_map

MODEL_NAME = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
# Immutable Hugging Face commit of the validated snapshot.  Processor and model are always loaded
# from this exact revision so a preparation never depends on the moving ``main`` branch.
MODEL_REVISION = "2c6f153e4c23c229e2fa2b188eb250607e030cd8"
INSTALL_HINT = "pip install 'splatpilot[kitscenes]'"


class SemanticModelError(RuntimeError):
    """Raised when the SegFormer weights or dependencies are unavailable."""


class SemanticSegmenter(Protocol):
    """Maps an RGB ``PIL.Image`` to a ``uint8`` HxW Cityscapes class map."""

    def __call__(self, image) -> np.ndarray: ...


def _describe_cache() -> str:
    hints = [f"HF_HOME={os.environ.get('HF_HOME', '<unset>')}"]
    for key in ("HF_HUB_CACHE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if key in os.environ:
            hints.append(f"{key}={os.environ[key]}")
    return ", ".join(hints)


class SegformerSemanticSegmenter:
    """Thin wrapper around the validated SegFormer inference path."""

    def __init__(self, device: str = "cuda:0", model_name: str = MODEL_NAME, revision: str = MODEL_REVISION) -> None:
        if not isinstance(revision, str) or not revision:
            raise SemanticModelError("a pinned model revision (commit hash) is required")
        try:
            import torch
            from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise SemanticModelError(
                f"semantic extraction requires the optional KITScenes dependencies "
                f"(transformers, huggingface-hub, safetensors): {INSTALL_HINT} ({exc})"
            ) from exc
        try:
            # Processor and model share the same immutable revision by construction.
            processor = AutoImageProcessor.from_pretrained(model_name, revision=revision)
            model = SegformerForSemanticSegmentation.from_pretrained(model_name, revision=revision)
        except (OSError, EnvironmentError, ValueError) as exc:
            raise SemanticModelError(
                f"could not load the required SegFormer model {model_name!r} at revision {revision}. "
                f"It must exist in the Hugging Face cache at that exact revision or be downloadable from the Hub. "
                f"Check network access and the cache configuration ({_describe_cache()}); "
                f"to pre-populate the cache run "
                f"`huggingface-cli download {model_name} --revision {revision}`. Underlying error: {exc}"
            ) from exc
        if int(model.config.num_labels) != NUM_SEMANTIC_CLASSES:
            raise SemanticModelError(
                f"Expected {NUM_SEMANTIC_CLASSES} Cityscapes classes, got {model.config.num_labels}"
            )
        model.eval()
        model.to(device)
        self._torch = torch
        self.device = device
        self.model_name = model_name
        self.model_revision = revision
        self.processor = processor
        self.model = model
        self.id2label = {int(k): v for k, v in model.config.id2label.items()}

    def __call__(self, image) -> np.ndarray:
        import torch.nn.functional as F

        torch = self._torch
        original_width, original_height = image.size
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            outputs = self.model(**inputs)
            logits = F.interpolate(
                outputs.logits,
                size=(original_height, original_width),
                mode="bilinear",
                align_corners=False,
            )
            mask = logits.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()
        validate_semantic_map(mask, original_height, original_width, origin="SegFormer output")
        return mask


def cached_snapshot(model_name: str = MODEL_NAME, revision: str = MODEL_REVISION) -> str | None:
    """Commit hash of the locally cached snapshot for ``revision`` (diagnostic only), or ``None``.

    Uses the installed Hugging Face tooling and the standard cache
    configuration; nothing machine-specific is hard-coded.
    """
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    try:
        located = try_to_load_from_cache(model_name, "config.json", revision=revision)
    except Exception:  # noqa: BLE001 - any cache inspection failure means "unknown"
        return None
    if not isinstance(located, str):
        return None
    snapshot = Path(located).parent
    return snapshot.name if snapshot.parent.name == "snapshots" else None


def load_segformer(device: str = "cuda:0", model_name: str = MODEL_NAME, revision: str = MODEL_REVISION) -> SegformerSemanticSegmenter:
    return SegformerSemanticSegmenter(device=device, model_name=model_name, revision=revision)


@dataclass
class SemanticSummary:
    written: int = 0
    skipped: int = 0
    regenerated: int = 0
    class_counts: np.ndarray = field(default_factory=lambda: np.zeros(NUM_SEMANTIC_CLASSES, dtype=np.int64))

    @property
    def total(self) -> int:
        return self.written + self.skipped

    def distribution(self) -> dict[int, float]:
        total = int(self.class_counts.sum())
        return {
            index: (100.0 * int(count) / total if total else 0.0)
            for index, count in enumerate(self.class_counts)
        }


def _save_npy_atomic(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with open(temporary, "wb") as handle:
        np.save(handle, array)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _existing_is_valid(path: Path, height: int, width: int) -> bool:
    try:
        validate_semantic_map(np.load(path), height, width)
    except Exception:  # noqa: BLE001 - any corrupt file is regenerated
        return False
    return True


def extract_semantics(
    scene_root: str | Path,
    meta: dict,
    segmenter: SemanticSegmenter,
    *,
    overwrite: bool = False,
    progress: Callable[[str], None] | None = None,
) -> SemanticSummary:
    """Write one ``uint8`` class map per converted image.

    Existing valid maps are reused unless ``overwrite`` is set; corrupt or
    mismatched maps are regenerated.  Every written map is validated for
    shape, dtype and label range exactly like the reference script.
    """
    from PIL import Image

    root = Path(scene_root)
    summary = SemanticSummary()
    for frame in meta["frames"]:
        rgb_path = root / frame["rgb_path"]
        semantic_path = semantic_path_for(root, frame["rgb_path"])
        height, width = int(frame["height"]), int(frame["width"])
        if semantic_path.exists() and not overwrite:
            if _existing_is_valid(semantic_path, height, width):
                mask = np.load(semantic_path)
                summary.class_counts += np.bincount(mask.reshape(-1), minlength=NUM_SEMANTIC_CLASSES)[:NUM_SEMANTIC_CLASSES]
                summary.skipped += 1
                continue
            summary.regenerated += 1
        image = Image.open(rgb_path).convert("RGB")
        mask = np.asarray(segmenter(image))
        validate_semantic_map(mask, image.size[1], image.size[0], origin=str(rgb_path))
        if (image.size[1], image.size[0]) != (height, width):
            raise RuntimeError(
                f"{rgb_path}: image size {image.size[1]}x{image.size[0]} does not match metadata {height}x{width}"
            )
        _save_npy_atomic(semantic_path, mask)
        summary.class_counts += np.bincount(mask.reshape(-1), minlength=NUM_SEMANTIC_CLASSES)[:NUM_SEMANTIC_CLASSES]
        summary.written += 1
        if progress is not None:
            progress(f"semantics {summary.written + summary.skipped}/{len(meta['frames'])}")
    return summary
