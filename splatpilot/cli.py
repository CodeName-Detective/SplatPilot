import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="splatpilot")
    subcommands = parser.add_subparsers(dest="command", required=True)

    for inspect_name in ("inspect", "inspect-asset"):
        inspect = subcommands.add_parser(inspect_name, help="validate and inspect a renderer asset")
        inspect.add_argument("asset")

    render = subcommands.add_parser("render-video", help="render recorded six-camera playback")
    render.add_argument("--asset", required=True)
    render.add_argument("--output", required=True)
    render.add_argument("--fps", type=float, default=10.0)
    render.add_argument("--max-frames", type=int)

    build = subcommands.add_parser("build", help="build or resume a renderer asset from raw KITScenes data")
    from splatpilot.build.cli_args import add_build_arguments

    add_build_arguments(build)

    drive = subcommands.add_parser("drive", help="interactively drive a camera through an asset")
    drive.add_argument("--asset", required=True)
    drive.add_argument("--camera", default="front_camera")
    drive.add_argument("--view", choices=("front", "surround"), default="front")
    drive.add_argument("--timestamp", type=float)
    drive.add_argument("--end-policy", choices=("clamp", "loop", "stop"), default="clamp")
    drive.add_argument("--headless", action="store_true")
    drive.add_argument("--script", default="w:20,wa:15,w:10,wd:15,w:10,s:10")
    drive.add_argument("--fixed-dt", type=float, default=0.1)
    drive.add_argument("--record")
    drive.add_argument("--screenshot")

    web = subcommands.add_parser("web", help="browser driving client: scene dropdown, WASD driving, live render stream")
    web.add_argument("--asset-root", action="append", default=[],
                     help="directory searched (3 levels deep) for renderer assets; repeatable. Defaults: ./RENDERER_BUILDS, "
                          "the repository RENDERER_BUILDS and $SPLATPILOT_ASSET_ROOTS")
    web.add_argument("--host", default="127.0.0.1", help="bind address (keep 127.0.0.1 and use an SSH tunnel)")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--gpu", help="physical GPU index: sets CUDA_VISIBLE_DEVICES before the renderer loads")
    web.add_argument("--device", default="cuda")
    web.add_argument("--jpeg-quality", type=int, default=85)
    web.add_argument("--view", default="front_camera", help="initial view: a camera name, 'cockpit' (front + strip of the other five) or 'surround'")
    web.add_argument("--log-level", default="info")

    args = parser.parse_args()
    if args.command == "web":
        import os

        if args.gpu is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        try:
            import fastapi  # noqa: F401
            import uvicorn  # noqa: F401
        except ImportError as exc:
            parser.error(f"'splatpilot web' needs the optional web dependencies ({exc.name} is missing): "
                         "python -m pip install -e '.[web]'")
        from splatpilot.web.catalog import default_asset_roots
        from splatpilot.web.server import run_server

        run_server(
            default_asset_roots(args.asset_root), host=args.host, port=args.port, device=args.device,
            jpeg_quality=args.jpeg_quality, default_view=args.view, log_level=args.log_level,
        )
        return

    if args.command == "build":
        import os
        from pathlib import Path
        from splatpilot.build.cli_args import run_build

        code = run_build(args, parser)
        if code:
            raise SystemExit(code)
        return

    if args.command == "drive":
        from splatpilot.interactive.app import run_drive

        summary = run_drive(
            args.asset, camera_name=args.camera, view=args.view, timestamp=args.timestamp,
            end_policy=args.end_policy,
            headless=args.headless, script=args.script, fixed_dt=args.fixed_dt,
            record=args.record, screenshot=args.screenshot,
        )
        print(
            f"Drive ended: frames={summary['frames']} "
            f"steady_average_render_fps={summary['steady_average_render_fps']:.2f} "
            f"median_render_fps={summary['median_render_fps']:.2f}"
            f" per_camera_latency_ms={summary['per_camera_average_latency'] * 1000:.2f}"
            f" compositor_ms={summary['average_compositor_seconds'] * 1000:.2f}"
            f" view={summary['view']}"
        )
        return

    from splatpilot.assets import RendererAsset

    asset = RendererAsset.load(args.asset)
    if args.command in {"inspect", "inspect-asset"}:
        print(f"scene: {asset.manifest.dataset.scene_id}")
        print(f"frames: {len(asset.frames)}")
        print(f"cameras: {', '.join(asset.camera_names)}")
        print(f"actors: {', '.join(asset.actor_ids)}")
        return

    from splatpilot.datasets.kitscenes.ego import CAMERA_NAMES
    from splatpilot.runtime.video import render_recorded_video
    cameras = CAMERA_NAMES if asset.manifest.dataset.name == "kitscenes" else asset.camera_names
    output = render_recorded_video(
        asset, args.output, camera_names=cameras, fps=args.fps, max_frames=args.max_frames,
    )
    print(f"Video written: {output}")


if __name__ == "__main__":
    main()
