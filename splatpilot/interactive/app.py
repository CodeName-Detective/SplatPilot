from __future__ import annotations

import time
import statistics
from pathlib import Path

from splatpilot.assets import RendererAsset
from splatpilot.runtime import WorldRenderer

from .controls import KeyboardController, ScriptedController, parse_script
from .driver import InteractiveDriver
from splatpilot.runtime.video import compose_camera_grid


def _bgr_image(rgb):
    import cv2
    import numpy as np

    image = rgb.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor((image * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def run_drive(
    renderer_asset: str | Path,
    *,
    camera_name: str = "front_camera",
    view: str = "front",
    timestamp: float | None = None,
    end_policy: str = "clamp",
    headless: bool = False,
    script: str = "w:20,wa:15,w:10,wd:15,w:10,s:10",
    fixed_dt: float = 0.1,
    record: str | Path | None = None,
    screenshot: str | Path | None = None,
) -> dict[str, float | int | str]:
    import cv2

    asset = RendererAsset.load(renderer_asset)
    renderer = WorldRenderer.from_asset(asset)
    driver = InteractiveDriver(
        asset, renderer, view=view, camera_name=camera_name,
        timestamp=timestamp, end_policy=end_policy,
    )
    controller = ScriptedController(parse_script(script)) if headless else KeyboardController()
    writer = None
    record_path = Path(record).expanduser().resolve() if record else None
    screenshot_path = Path(screenshot).expanduser().resolve() if screenshot else None
    if record_path:
        record_path.parent.mkdir(parents=True, exist_ok=True)
    if screenshot_path:
        screenshot_path.parent.mkdir(parents=True, exist_ok=True)

    frames = 0
    render_fps_total = 0.0
    render_fps_samples: list[float] = []
    compositor_samples: list[float] = []
    previous = time.perf_counter()
    last_log = previous
    last_image = None
    window_name = f"splatpilot drive — {view}"
    if not headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        print("Controls: W/S forward/reverse, A/D yaw, R reset, Q or Esc quit")

    try:
        while True:
            command = controller.poll()
            if command.quit:
                break
            now = time.perf_counter()
            dt = fixed_dt if headless else max(1e-3, now - previous)
            previous = now
            drive_frame = driver.step(command, dt)
            compositor_start = time.perf_counter()
            images = {name: _bgr_image(result.rgb) for name, result in drive_frame.results.items()}
            image = (
                images[camera_name] if view == "front"
                else compose_camera_grid(images, driver.camera_names, columns=3)
            )
            compositor_samples.append(time.perf_counter() - compositor_start)
            telemetry = driver.telemetry(drive_frame)
            cv2.putText(image, telemetry, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(image, "W/S move  A/D yaw  R reset  Q quit", (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 0), 1, cv2.LINE_AA)
            if writer is None and record_path is not None:
                writer = cv2.VideoWriter(
                    str(record_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0,
                    (image.shape[1], image.shape[0]),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"could not open video writer: {record_path}")
            if writer is not None:
                writer.write(image)
            if not headless:
                cv2.imshow(window_name, image)
            last_image = image
            frames += 1
            render_fps_total += drive_frame.render_fps
            render_fps_samples.append(drive_frame.render_fps)
            if headless or now - last_log >= 1.0:
                print(telemetry)
                last_log = now
    finally:
        if writer is not None:
            writer.release()
        if not headless:
            cv2.destroyWindow(window_name)

    if last_image is not None and screenshot_path is not None:
        cv2.imwrite(str(screenshot_path), last_image)
    steady_samples = render_fps_samples[1:] or render_fps_samples
    return {
        "frames": frames,
        "average_render_fps": render_fps_total / max(frames, 1),
        "steady_average_render_fps": sum(steady_samples) / max(len(steady_samples), 1),
        "median_render_fps": statistics.median(steady_samples) if steady_samples else 0.0,
        "per_camera_average_latency": (
            sum(1.0 / sample for sample in steady_samples) / max(len(steady_samples), 1)
            / len(driver.camera_names)
        ),
        "average_compositor_seconds": sum(compositor_samples) / max(len(compositor_samples), 1),
        "view": view,
        "record": str(record_path) if record_path else "",
        "screenshot": str(screenshot_path) if screenshot_path else "",
    }
