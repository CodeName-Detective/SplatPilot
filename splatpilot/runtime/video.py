from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

from splatpilot.assets import RendererAsset
from splatpilot.core.types import RenderRequest
from splatpilot.runtime.renderer import WorldRenderer


def recorded_timeline(asset: RendererAsset, camera_names: Sequence[str]):
    grouped = defaultdict(dict)
    for frame in asset.frames:
        if frame.camera_name in camera_names:
            grouped[frame.timestamp][frame.camera_name] = frame
    timeline = []
    expected = set(camera_names)
    for timestamp in sorted(grouped):
        missing = expected - set(grouped[timestamp])
        if missing:
            raise ValueError(f"timestamp {timestamp} is missing cameras: {sorted(missing)}")
        timeline.append((timestamp, grouped[timestamp]))
    if not timeline:
        raise ValueError("renderer asset contains no frames for the requested cameras")
    return timeline


def compose_camera_grid(images: dict[str, object], camera_names: Sequence[str], columns: int = 3):
    import cv2
    import numpy as np

    if columns <= 0:
        raise ValueError("columns must be positive")
    ordered = [images[name] for name in camera_names]
    cell_height = min(image.shape[0] for image in ordered)
    cell_width = min(image.shape[1] for image in ordered)
    cells = [cv2.resize(image, (cell_width, cell_height), interpolation=cv2.INTER_AREA) for image in ordered]
    rows = []
    for start in range(0, len(cells), columns):
        row = cells[start : start + columns]
        while len(row) < columns:
            row.append(np.zeros_like(cells[0]))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def _rgb_tensor_to_bgr(image):
    import cv2
    import numpy as np

    rgb = image.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor((rgb * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def render_recorded_video(
    asset: RendererAsset,
    output: str | Path,
    *,
    renderer: WorldRenderer | None = None,
    camera_names: Sequence[str] | None = None,
    fps: float = 10.0,
    max_frames: int | None = None,
) -> Path:
    import cv2

    names = tuple(camera_names or asset.camera_names)
    timeline = recorded_timeline(asset, names)
    if max_frames is not None:
        timeline = timeline[:max_frames]
    renderer = renderer or WorldRenderer.from_asset(asset)
    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        for _, frames in timeline:
            images = {}
            for camera_name in names:
                frame = frames[camera_name]
                result = renderer.render(RenderRequest(
                    timestamp=frame.timestamp,
                    camera_name=camera_name,
                    world_from_camera=frame.world_from_camera,
                    camera_intrinsics=frame.intrinsics,
                    width=frame.width,
                    height=frame.height,
                ))
                images[camera_name] = _rgb_tensor_to_bgr(result.rgb)
            grid = compose_camera_grid(images, names)
            if writer is None:
                height, width = grid.shape[:2]
                writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError(f"could not open video writer: {output_path}")
            writer.write(grid)
    finally:
        if writer is not None:
            writer.release()
    return output_path
