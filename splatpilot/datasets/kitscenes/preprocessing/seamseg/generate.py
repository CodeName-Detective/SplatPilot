"""Generate ``seamseg_instances`` JSON files for a raw KITScenes clip into a build directory.

Derived from Mapillary Research SeamSeg (BSD-3-Clause); see THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from ..actor_extraction.instances import GENERATION_MANIFEST_NAME, GENERATION_STATUS, generation_manifest_matches
from ..metadata import write_json_atomic
from .checkpoint import SeamSegWeights
from .config import EXPORT_SETTINGS, SeamSegInferenceConfig
from .export import export_frame
from .inference import SeamSegInference
from .provenance import PINNED_UPSTREAM, PRODUCER_VERSION

MANIFEST_NAME = GENERATION_MANIFEST_NAME


@dataclass
class GenerationManifest:
    generation_id: str
    producer_version: str
    status: str
    upstream: dict
    weights: dict
    inference: dict
    export: dict
    software: dict
    cameras: list[str]
    frames: list[int]
    files: dict[str, dict[str, dict]] = field(default_factory=dict)  # camera -> frame -> {sha256, instances}
    started_at: str = ""
    finished_at: str = ""
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _software(device: str) -> dict:
    import numpy
    import PIL
    import torch

    resolved = torch.device(device)
    device_name = None
    if resolved.type == "cuda" and torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(resolved.index if resolved.index is not None else torch.cuda.current_device())
    return {
        "python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__, "pillow": PIL.__version__,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "device": str(resolved), "device_name": device_name,
    }


def _read_manifest(output: Path) -> dict | None:
    try:
        with open(output / MANIFEST_NAME, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) else None


def generate_instances(
    raw, output_dir: str | Path, weights: SeamSegWeights, cameras, frames, *,
    device: str = "cuda:0", config: SeamSegInferenceConfig = SeamSegInferenceConfig(),
    log: Callable[[str], None] = print, overwrite: bool = False,
) -> GenerationManifest:
    """Write ``<output_dir>/<camera>/<frame:010d>.json`` for every selected camera/frame plus a manifest.

    ``raw`` is a :class:`~..raw.RawScene`; images are read from
    ``raw.image_path(camera, frame)``.  An existing file is reused only when
    the directory's previous manifest attributes it to this exact producer
    (version, upstream commit, weights digest, inference and export settings)
    and its SHA-256 still equals the recorded one; anything else, or
    ``overwrite``, regenerates the file.  The manifest always covers the
    complete set and records EXPERIMENTAL status.
    """
    from PIL import Image

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    manifest = GenerationManifest(
        generation_id=uuid.uuid4().hex, producer_version=PRODUCER_VERSION, status=GENERATION_STATUS, upstream=PINNED_UPSTREAM,
        weights=weights.provenance(), inference=config.to_dict(), export=dict(EXPORT_SETTINGS),
        software=_software(device), cameras=[str(c) for c in cameras], frames=[int(f) for f in frames],
        started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    previous = None if overwrite else _read_manifest(output)
    if previous is not None and not generation_manifest_matches(previous, manifest.to_dict()):
        log(f"[seamseg] existing generated set under {output.name} was produced by a different generator/weights/settings: regenerating")
        previous = None
    engine = None
    total = len(cameras) * len(frames)
    done = 0
    for camera in cameras:
        manifest.files[camera] = {}
        (output / camera).mkdir(exist_ok=True)
        for frame in frames:
            target = output / camera / f"{frame:010d}.json"
            recorded = (previous or {}).get("files", {}).get(camera, {}).get(str(frame)) if previous is not None else None
            if recorded is not None and target.is_file() and recorded.get("sha256") == _sha256(target):
                manifest.files[camera][str(frame)] = {"sha256": recorded["sha256"], "instances": recorded.get("instances"), "reused": True}
                done += 1
                continue
            if engine is None:
                log(f"[seamseg] EXPERIMENTAL generated SeamSeg predictions: loading ported network on {device} "
                    f"({weights.kind} {weights.snapshot_sha256[:12]}, producer {PRODUCER_VERSION})")
                engine = SeamSegInference(weights, device=device, config=config)
            image_path = raw.image_path(camera, frame)
            with Image.open(image_path) as image:
                prediction = engine.predict(image.convert("RGB"))
            payload = export_frame(
                prediction, rel_path=os.path.basename(str(image_path)), num_stuff=config.num_stuff, paste_masks=engine.paste_masks,
            )
            write_json_atomic(target, payload)
            manifest.files[camera][str(frame)] = {"sha256": _sha256(target), "instances": len(payload["instances"]), "reused": False}
            done += 1
            if done % 10 == 0 or done == total:
                log(f"[seamseg] {done}/{total} images")
    manifest.finished_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest.seconds = time.perf_counter() - started
    write_json_atomic(output / MANIFEST_NAME, manifest.to_dict())
    return manifest
