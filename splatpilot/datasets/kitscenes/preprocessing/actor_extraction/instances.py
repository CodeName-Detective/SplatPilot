"""SeamSeg instance predictions shipped with KITScenes (``processed/seamseg_instances``).

File layout: ``<sequence>/processed/seamseg_instances/<camera>/<frame:010d>.json``::

    {"image_info": {"rel_path": ..., "original_size": [H, W], "batch_size": [...]},
     "instances": [{"id": int, "class": int, "objectness": float,
                    "bbox": [x0, y0, x1, y1], "mask_rle": "<COCO compressed RLE>"}, ...]}

Masks use the COCO compressed RLE string encoding at ``original_size``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ..raw import file_digest
from ..seamseg.config import EXPORT_SETTINGS, EXPORT_VERSION, SeamSegInferenceConfig
from ..seamseg.provenance import PINNED_UPSTREAM, PRODUCER_VERSION

SEAMSEG_DIRNAME = Path("processed") / "seamseg_instances"

# Producer provenance recovered from the surviving ``seamseg_r50_vistas`` archive
# (Mapillary Research SeamSeg, ResNet-50 body, trained on Mapillary Vistas; see
# docs/reconstruction.md).  These identify the taxonomy the instance
# files use; nothing here reads the archive at runtime.
# Recovered historical producer, consistent with the dataset predictions (archive metadata
# proves model/config/taxonomy; per-scene prediction files carry no producer manifest, so the
# association with this exact checkpoint is "consistent with", not cryptographically proven).
SEAMSEG_PRODUCER = {
    "family": "seamseg",
    "model": "seamseg_r50_vistas",
    "body": "resnet50",
    "taxonomy": "mapillary-vistas-65 (28 stuff + 37 thing)",
    "category_count": 65,
    "checkpoint": {
        "archive": "seamseg_r50_vistas.zip",
        "archive_sha256": "df4e4ce52b2f78bbe7a8bf958c4567de7384eeb08d96adb518f0d7f999b0cf73",
        "checkpoint_tar_sha256": "60d6ef967a68573b9e873b3b925ea7d245f183fc8cbd64a824bd6a6cb7712f98",
        "state_dict_sha256": "b6945c68eaa0a7b2128f4141d4f6b033e57221fb8bbce02e01252a93a93d0b4e",
        "metadata_sha256": "76bb637eb65af214f77272a48fcaab9488dfe0265035b27458fa10bd8ade8cce",
        "training_meta": {"epoch": 69, "global_step": 157500},
    },
    # inference/export settings embedded in the checkpoint's config (see docs/reconstruction.md)
    "inference": {
        "shortest_size": 1920, "longest_max_size": 2304,
        "rgb_mean": [0.41738699, 0.45732192, 0.46886091], "rgb_std": [0.25685097, 0.26509955, 0.29067996],
        "roi_score_threshold": 0.05, "roi_nms_threshold": 0.5, "roi_max_predictions": 256,
        "panoptic_score_threshold": 0.5, "panoptic_overlap_threshold": 0.5, "min_stuff_area": 4096,
    },
    "export_version": EXPORT_VERSION,
}
CAR_CATEGORY = {"class": 58, "name": "object--vehicle--car", "vistas_original_id": 55}
FRAME_STEM_DIGITS = 10
SEAMSEG_SOURCE_MODES = ("auto", "existing", "generate")
SOURCE_DATASET_SUPPLIED = "dataset_supplied"
SOURCE_GENERATED = "generated"
GENERATED_SEAMSEG_DIRNAME = Path("preprocessing") / "seamseg_instances"

# Identity of the in-repository producer used when predictions are generated (the ported upstream
# inference path + reconstructed KITScenes exporter).  Part of the preparation identity only when a
# preparation actually generates; dataset-supplied preparations depend on SEAMSEG_PRODUCER alone.
GENERATION_STATUS = "experimental"  # generated predictions approximate the historical producer; see docs
GENERATION_MANIFEST_NAME = "generation_manifest.json"


def _normalized(value):
    """JSON round-trip so tuples compare equal to the lists read back from manifests."""
    return json.loads(json.dumps(value))


SEAMSEG_GENERATOR = _normalized({
    "status": GENERATION_STATUS,
    "producer_version": PRODUCER_VERSION,
    "upstream_repository": PINNED_UPSTREAM["repository"],
    "upstream_commit": PINNED_UPSTREAM["commit"],
    "weights_sha256": SEAMSEG_PRODUCER["checkpoint"]["checkpoint_tar_sha256"],
    "inference": SeamSegInferenceConfig().to_dict(),
    "export": dict(EXPORT_SETTINGS),
})


def generation_manifest_matches(manifest: dict, expected: dict) -> bool:
    """Whether a ``generation_manifest.json`` payload attributes its files to ``expected``'s generator.

    ``expected`` is either :data:`SEAMSEG_GENERATOR` or another manifest; producer
    version, upstream commit, weights snapshot digest, inference and export
    settings must all agree.
    """
    def field(payload: dict, *keys):
        value = payload
        for key in keys:
            if not isinstance(value, dict):
                return None
            value = value.get(key)
        return value

    def upstream_commit(payload):
        return field(payload, "upstream", "commit") if isinstance(payload.get("upstream"), dict) else payload.get("upstream_commit")

    def weights_sha(payload):
        return field(payload, "weights", "snapshot_sha256") if isinstance(payload.get("weights"), dict) else payload.get("weights_sha256")

    return (
        manifest.get("producer_version") == expected.get("producer_version")
        and upstream_commit(manifest) == upstream_commit(expected)
        and weights_sha(manifest) == weights_sha(expected)
        and _normalized(manifest.get("inference")) == _normalized(expected.get("inference"))
        and _normalized(manifest.get("export")) == _normalized(expected.get("export"))
    )


def validate_generated_set(generated_dir: str | Path, cameras, frames, *, expected: dict = SEAMSEG_GENERATOR) -> dict:
    """Return the manifest of a generated directory after proving it covers the selection with the expected generator.

    Raises ``ValueError`` when the manifest is missing or malformed, was written
    by another producer version / upstream commit / weights / settings, does not
    list a selected camera or frame, or when a selected file's SHA-256 differs
    from the recorded one.
    """
    root = Path(generated_dir)
    path = root / GENERATION_MANIFEST_NAME
    if not path.is_file():
        raise ValueError(f"{root}: generated SeamSeg set has no {GENERATION_MANIFEST_NAME}")
    try:
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
            raise TypeError("manifest must be an object with a files mapping")
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(f"{path}: malformed generation manifest ({exc})") from exc
    if not generation_manifest_matches(manifest, expected):
        raise ValueError(
            f"{path}: generated set was produced by a different generator "
            f"(producer {manifest.get('producer_version')!r}, upstream {manifest.get('upstream', {}).get('commit') if isinstance(manifest.get('upstream'), dict) else None!r}, "
            f"weights {manifest.get('weights', {}).get('snapshot_sha256') if isinstance(manifest.get('weights'), dict) else None!r}) "
            f"than the current one (producer {expected.get('producer_version')!r})"
        )
    for camera in cameras:
        recorded_camera = manifest["files"].get(camera)
        if not isinstance(recorded_camera, dict):
            raise ValueError(f"{path}: camera {camera!r} is not covered by the generation manifest")
        for frame in frames:
            record = recorded_camera.get(str(frame))
            file = root / camera / f"{frame:010d}.json"
            if not isinstance(record, dict) or "sha256" not in record:
                raise ValueError(f"{path}: {camera}/{frame:010d}.json is not covered by the generation manifest")
            if not file.is_file():
                raise ValueError(f"{root}: {camera}/{frame:010d}.json listed in the manifest is missing")
            if file_digest(file) != record["sha256"]:
                raise ValueError(f"{root}: {camera}/{frame:010d}.json does not match the digest recorded in the generation manifest")
    return manifest
WEIGHTS_OPTION_HINT = (
    "supply the seamseg_r50_vistas archive (or its .tar snapshot) with --seamseg-weights / "
    "SPLATPILOT_SEAMSEG_WEIGHTS (CC BY-NC-SA 4.0, never bundled) and install the optional extra "
    "(pip install 'splatpilot[seamseg]'), or provide the dataset's processed/seamseg_instances files, "
    "or pass --actors / --no-actors"
)


class SeamSegGenerationUnavailable(RuntimeError):
    """Raised when predictions must be generated but the producer cannot run (weights or dependencies missing)."""


def generation_requirements(weights_path=None) -> list[str]:
    """Human-readable list of what prevents SeamSeg generation right now (empty when it can run).

    Checks the weights location (explicit path or ``SPLATPILOT_SEAMSEG_WEIGHTS``)
    and the optional dependencies; the SHA-256 of the weights is verified when they are loaded.
    """
    from ..seamseg.checkpoint import WEIGHTS_ENV, resolve_weights_path

    missing = []
    path = resolve_weights_path(weights_path)
    if path is None:
        missing.append(f"SeamSeg weights not supplied (--seamseg-weights or {WEIGHTS_ENV})")
    elif not path.is_file():
        missing.append(f"SeamSeg weights file does not exist: {path}")
    for module, hint in (("torch", "PyTorch"), ("PIL", "pillow")):
        try:
            __import__(module)
        except ImportError:
            missing.append(f"{hint} is not importable")
    return missing


def seamseg_source_plan(sequence_dir: str | Path, cameras, frames, *, mode: str = "auto") -> str:
    """Which source the policy will use for the clip: ``dataset_supplied`` or ``generate`` (no side effects).

    ``existing`` with an incomplete dataset set still reports ``dataset_supplied``; the error is
    raised by :func:`resolve_seamseg_source`.
    """
    if mode not in SEAMSEG_SOURCE_MODES:
        raise ValueError(f"unknown SeamSeg source mode {mode!r}; expected one of {SEAMSEG_SOURCE_MODES}")
    if mode == "generate":
        return SOURCE_GENERATED
    dataset_dir = Path(sequence_dir) / SEAMSEG_DIRNAME
    complete = all((dataset_dir / camera / f"{frame:010d}.json").is_file() for camera in cameras for frame in frames)
    return SOURCE_DATASET_SUPPLIED if (complete or mode == "existing") else SOURCE_GENERATED


def resolve_seamseg_source(
    sequence_dir: str | Path, build_dir: str | Path | None, cameras, frames, *, mode: str = "auto",
    generator: Callable[[Path], None] | None = None,
) -> tuple[Path, str]:
    """Pick one consistent SeamSeg source for the selected clip.

    Returns ``(directory holding <camera>/<frame>.json, source)`` where
    ``source`` is ``dataset_supplied`` (raw ``processed/seamseg_instances``,
    read-only) or ``generated`` (``<build_dir>/preprocessing/seamseg_instances``;
    ``build_dir=None`` means no generated predictions can exist).
    ``existing`` requires every selected file from the dataset; ``generate``
    requires generated predictions; ``auto`` uses the dataset files when the
    selected clip is complete and otherwise needs generation.  When generation
    is needed and ``generator`` is given it is called with the generated
    directory and must write every selected file; without a generator the
    call fails with :class:`SeamSegGenerationUnavailable`.  A clip is never
    served from a mix of the two sources.
    """
    if mode not in SEAMSEG_SOURCE_MODES:
        raise ValueError(f"unknown SeamSeg source mode {mode!r}; expected one of {SEAMSEG_SOURCE_MODES}")
    dataset_dir = Path(sequence_dir) / SEAMSEG_DIRNAME
    generated_dir = Path(build_dir) / GENERATED_SEAMSEG_DIRNAME if build_dir is not None else None

    def missing(root: Path | None) -> list[str]:
        if root is None:
            return [f"{camera}/{frame:010d}.json" for camera in cameras for frame in frames]
        return [f"{camera}/{frame:010d}.json" for camera in cameras for frame in frames if not (root / camera / f"{frame:010d}.json").is_file()]
    dataset_missing = missing(dataset_dir)
    if mode == "existing":
        if dataset_missing:
            raise FileNotFoundError(
                f"dataset-supplied SeamSeg instances under {dataset_dir} are incomplete for the selected clip "
                f"({len(dataset_missing)} missing, e.g. {dataset_missing[:3]})"
            )
        return dataset_dir, SOURCE_DATASET_SUPPLIED
    if mode == "auto" and not dataset_missing:
        return dataset_dir, SOURCE_DATASET_SUPPLIED
    reason = (
        f"SeamSeg predictions for the selected clip must be generated from the camera images (mode {mode!r}, "
        f"dataset files {'complete' if not dataset_missing else f'incomplete ({len(dataset_missing)} missing)'} under {dataset_dir})"
    )
    stale = None
    if generated_dir is not None and not missing(generated_dir):
        # a complete generated set is reused only with proven provenance (manifest of the current generator,
        # recorded per-file digests); anything else is regenerated or refused, never silently adopted
        try:
            validate_generated_set(generated_dir, cameras, frames)
            return generated_dir, SOURCE_GENERATED
        except ValueError as exc:
            stale = str(exc)
    if generator is None or generated_dir is None:
        detail = f"; an existing generated set cannot be reused ({stale})" if stale else ""
        raise SeamSegGenerationUnavailable(f"{reason}, but no generator is available here{detail}: {WEIGHTS_OPTION_HINT}")
    generator(generated_dir)
    still_missing = missing(generated_dir)
    if still_missing:
        raise SeamSegGenerationUnavailable(
            f"{reason}; generation into {generated_dir} left {len(still_missing)} files missing, e.g. {still_missing[:3]}"
        )
    try:
        validate_generated_set(generated_dir, cameras, frames)
    except ValueError as exc:
        raise SeamSegGenerationUnavailable(f"{reason}; the generated set under {generated_dir} failed provenance validation: {exc}") from exc
    return generated_dir, SOURCE_GENERATED


@dataclass(frozen=True)
class Detection:
    frame: int
    camera: str
    local_id: int
    class_id: int
    score: float
    bbox: tuple[float, float, float, float]
    mask_rle: str
    image_height: int
    image_width: int

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0])

    @property
    def diagonal(self) -> float:
        return float(np.hypot(self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1]))

    def mask(self) -> np.ndarray:
        return rle_to_mask(self.mask_rle, self.image_height, self.image_width)


def rle_counts(encoded: str) -> list[int]:
    """Decode the COCO compressed RLE string (LEB128-like, 5 bits per char, delta on odd runs)."""
    counts: list[int] = []
    position = 0
    while position < len(encoded):
        value = 0
        shift = 0
        more = True
        while more:
            char = ord(encoded[position]) - 48
            value |= (char & 0x1F) << (5 * shift)
            more = bool(char & 0x20)
            position += 1
            shift += 1
            if not more and (char & 0x10):
                value |= -1 << (5 * shift)
        if len(counts) > 2:
            value += counts[-2]
        counts.append(value)
    return counts


def rle_to_mask(encoded: str, height: int, width: int) -> np.ndarray:
    """Return a boolean ``height x width`` mask (COCO RLE is column-major)."""
    counts = rle_counts(encoded)
    flat = np.zeros(height * width, dtype=bool)
    position = 0
    value = False
    for run in counts:
        if run < 0 or position + run > flat.size:
            raise ValueError("malformed RLE mask: run exceeds image size")
        if value:
            flat[position:position + run] = True
        position += run
        value = not value
    if position != flat.size:
        raise ValueError(f"malformed RLE mask: runs cover {position} of {flat.size} pixels")
    return flat.reshape((width, height)).T


def mask_to_rle(mask: np.ndarray) -> str:
    """Inverse of :func:`rle_to_mask` (used for fixtures and round-trip tests)."""
    flat = np.asarray(mask, dtype=bool).T.reshape(-1)
    # run boundaries (vectorized): the first run is always the initial stretch of False pixels (possibly empty)
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    edges = np.concatenate(([0], changes, [flat.size]))
    counts = np.diff(edges).tolist()
    if flat.size and flat[0]:
        counts.insert(0, 0)
    encoded = []
    for index, count in enumerate(counts):
        x = count - counts[index - 2] if index > 2 else count
        more = True
        while more:
            char = x & 0x1F
            x >>= 5
            more = (x != -1) if (char & 0x10) else (x != 0)
            if more:
                char |= 0x20
            encoded.append(chr(char + 48))
    return "".join(encoded)


def instance_path(sequence_dir: str | Path, camera: str, frame: int) -> Path:
    return Path(sequence_dir) / SEAMSEG_DIRNAME / camera / f"{frame:010d}.json"


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def validate_rel_path(rel_path, *, camera: str, origin: str) -> int:
    """Validate ``image_info.rel_path`` and return its integer frame stem.

    Accepted forms are ``<stem>.<ext>`` or ``<camera>/<stem>.<ext>`` where the
    stem is a ``FRAME_STEM_DIGITS``-digit integer and the extension an image
    suffix.  Absolute paths, parent references, other directories or another
    camera are rejected.  KITScenes stores the original capture name, so the
    stem is the frame index plus a clip offset; :func:`validate_frame_offsets`
    checks that offset is constant over the selected frames and cameras.
    """
    if not isinstance(rel_path, str) or not rel_path:
        raise ValueError(f"{origin}: image_info.rel_path must be a non-empty string, got {rel_path!r}")
    normalized = rel_path.replace("\\", "/")
    if normalized.startswith("/") or normalized.startswith("//") or ":" in normalized.split("/")[0]:
        raise ValueError(f"{origin}: image_info.rel_path must be relative, got {rel_path!r}")
    parts = normalized.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"{origin}: image_info.rel_path contains empty or parent components: {rel_path!r}")
    if len(parts) > 2:
        raise ValueError(f"{origin}: image_info.rel_path has an unexpected hierarchy: {rel_path!r}")
    if len(parts) == 2 and parts[0] != camera:
        raise ValueError(f"{origin}: image_info.rel_path names camera {parts[0]!r}, expected {camera!r}")
    filename = parts[-1]
    stem, dot, suffix = filename.rpartition(".")
    if not dot or f".{suffix.lower()}" not in IMAGE_SUFFIXES:
        raise ValueError(f"{origin}: image_info.rel_path must name an image file, got {rel_path!r}")
    if not (stem.isdigit() and len(stem) == FRAME_STEM_DIGITS):
        raise ValueError(f"{origin}: image_info.rel_path stem must be a {FRAME_STEM_DIGITS}-digit frame number, got {rel_path!r}")
    return int(stem)


def validate_frame_offsets(stems: dict[tuple[str, int], int]) -> int:
    """``{(camera, frame): rel_path stem}`` must share one constant ``stem - frame`` offset."""
    offsets = {stem - frame for (_, frame), stem in stems.items()}
    if len(offsets) != 1:
        bad = sorted((camera, frame, stem - frame) for (camera, frame), stem in stems.items())[:5]
        raise ValueError(
            f"SeamSeg image_info.rel_path frame numbers do not follow one clip offset: offsets {sorted(offsets)} "
            f"(camera, frame, offset examples {bad})"
        )
    return offsets.pop()


def validate_instance_record(item, *, height: int, width: int, origin: str, validate_masks: bool = True) -> tuple[int, int, float, tuple, str]:
    """Structural validation of one instance regardless of its class; returns the parsed fields."""
    try:
        local_id = int(item["id"])
        item_class = int(item["class"])
        score = float(item["objectness"])
        bbox = tuple(float(v) for v in item["bbox"])
        mask_rle = item["mask_rle"]
        if len(bbox) != 4 or not isinstance(mask_rle, str):
            raise ValueError("bbox must have four values and mask_rle must be a string")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"malformed SeamSeg instance in {origin}: {item!r} ({exc})") from exc
    if not all(np.isfinite(bbox)) or not np.isfinite(score):
        raise ValueError(f"{origin}: instance {local_id} has non-finite bbox or score")
    if not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
        raise ValueError(f"{origin}: instance {local_id} bbox {list(bbox)} has zero or negative area")
    if not (0 <= bbox[0] and bbox[2] <= width and 0 <= bbox[1] and bbox[3] <= height):
        raise ValueError(f"{origin}: instance {local_id} bbox {list(bbox)} is outside the {width}x{height} image")
    if validate_masks:
        try:
            rle_to_mask(mask_rle, height, width)
        except ValueError as exc:
            raise ValueError(f"{origin}: instance {local_id}: {exc}") from exc
    return local_id, item_class, score, bbox, mask_rle


@dataclass(frozen=True)
class FrameInstances:
    detections: list           # class-filtered detections, ascending instance id
    rel_path_stem: int         # integer stem of image_info.rel_path
    instance_count: int        # all classes, after structural validation
    batch_size: tuple | None


def load_frame_instances(
    sequence_dir: str | Path, camera: str, frame: int, *, class_id: int | None,
    expected_size: tuple[int, int] | None = None, validate_masks: bool = True, instances_root: str | Path | None = None,
    class_ids: tuple[int, ...] | None = None,
) -> FrameInstances:
    """Load one frame's instance file with full structural validation.

    Every instance record is validated (unique id, finite numbers, positive
    area, image bounds, RLE coverage of exactly ``H x W``) before any class
    filtering, so a malformed non-car record still fails the file.  The image
    size must equal ``expected_size`` (height, width) when given, and
    ``image_info.rel_path`` must pass :func:`validate_rel_path` for ``camera``.
    """
    path = instance_path(sequence_dir, camera, frame) if instances_root is None else Path(instances_root) / camera / f"{frame:010d}.json"
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    try:
        info = payload["image_info"]
        height, width = (int(v) for v in info["original_size"])
        raw_instances = payload["instances"]
        if not isinstance(raw_instances, list):
            raise TypeError("instances must be a list")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"malformed SeamSeg instance file: {path}: {exc}") from exc
    if height <= 0 or width <= 0:
        raise ValueError(f"{path}: invalid original_size {[height, width]}")
    if expected_size is not None and (height, width) != tuple(expected_size):
        raise ValueError(f"{path}: original_size {[height, width]} does not match the camera resolution {list(expected_size)}")
    stem = validate_rel_path(info.get("rel_path"), camera=camera, origin=str(path))
    batch = info.get("batch_size")
    if batch is not None and not (isinstance(batch, list) and len(batch) == 2 and all(isinstance(v, int) and v > 0 for v in batch)):
        raise ValueError(f"{path}: image_info.batch_size must be two positive integers, got {batch!r}")
    detections = []
    seen: set[int] = set()
    for item in raw_instances:
        local_id, item_class, score, bbox, mask_rle = validate_instance_record(
            item, height=height, width=width, origin=str(path), validate_masks=validate_masks,
        )
        if local_id in seen:
            raise ValueError(f"{path}: duplicate instance id {local_id}")
        seen.add(local_id)
        if class_ids is not None:
            if item_class not in class_ids:
                continue
        elif class_id is not None and item_class != class_id:
            continue
        detections.append(Detection(
            frame=frame, camera=camera, local_id=local_id, class_id=item_class, score=score,
            bbox=bbox, mask_rle=mask_rle, image_height=height, image_width=width,
        ))
    detections.sort(key=lambda det: det.local_id)
    return FrameInstances(detections, stem, len(raw_instances), tuple(batch) if batch else None)


def load_detections(sequence_dir: str | Path, camera: str, frame: int, *, class_id: int | None, **kwargs) -> list[Detection]:
    """Class-filtered detections of one frame (see :func:`load_frame_instances`)."""
    return load_frame_instances(sequence_dir, camera, frame, class_id=class_id, **kwargs).detections


def available_cameras(sequence_dir: str | Path) -> tuple[str, ...]:
    root = Path(sequence_dir) / SEAMSEG_DIRNAME
    if not root.is_dir():
        return ()
    return tuple(sorted(path.name for path in root.iterdir() if path.is_dir()))
