#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from splatpilot.assets.package import package_hugsim_export


def main() -> None:
    parser = argparse.ArgumentParser(description="Package a validated HUGSIM export as a renderer asset")
    parser.add_argument("--source-export", required=True)
    parser.add_argument("--pca-assets", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--dataset", default="kitscenes")
    parser.add_argument("--ground-iteration", type=int, default=30_000)
    args = parser.parse_args()
    asset = package_hugsim_export(
        args.source_export, args.pca_assets, args.output,
        scene_id=args.scene_id, dataset=args.dataset, ground_iteration=args.ground_iteration,
    )
    print(f"Validated renderer asset: {asset.root}")


if __name__ == "__main__":
    main()
