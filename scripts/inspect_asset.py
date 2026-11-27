#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from splatpilot.assets import RendererAsset


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and inspect a renderer asset")
    parser.add_argument("asset")
    args = parser.parse_args()
    asset = RendererAsset.load(args.asset)
    print(f"scene: {asset.manifest.dataset.scene_id}")
    print(f"backend: {asset.manifest.backend.name} v{asset.manifest.backend.version}")
    print(f"frames: {len(asset.frames)}")
    print(f"cameras: {', '.join(asset.camera_names)}")
    print(f"actors: {', '.join(asset.actor_ids)}")


if __name__ == "__main__":
    main()
