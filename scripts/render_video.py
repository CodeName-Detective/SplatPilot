#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from splatpilot.assets import RendererAsset
from splatpilot.datasets.kitscenes.ego import CAMERA_NAMES
from splatpilot.runtime.video import render_recorded_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Render recorded playback using only a renderer asset")
    parser.add_argument("--renderer_asset", "--asset", dest="asset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    asset = RendererAsset.load(args.asset)
    camera_names = CAMERA_NAMES if asset.manifest.dataset.name == "kitscenes" else asset.camera_names
    output = render_recorded_video(
        asset, args.output, camera_names=camera_names, fps=args.fps, max_frames=args.max_frames,
    )
    print(f"Video written: {output}")


if __name__ == "__main__":
    main()
