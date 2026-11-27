#!/usr/bin/env python3
"""Run actor extraction on a raw KITScenes scene and compare each stage with reference artifacts.

Reference directories hold the historical files (``car_tracklets_2d.json`` ...
``poc_actor_candidates.json``). Nothing in the reference directory is modified.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from splatpilot.datasets.kitscenes.preprocessing import load_raw_scene
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction import ActorExtractionConfig, extract_actors
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.compare import compare_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare reconstructed actor extraction with historical artifacts")
    parser.add_argument("--source-root", type=Path, required=True, help="raw KITScenes root")
    parser.add_argument("--scene", required=True, help="scene id, e.g. <sequence_id>_f000_049")
    parser.add_argument("--output", type=Path, required=True, help="directory receiving generated artifacts")
    parser.add_argument("--reference", type=Path, help="directory with historical artifacts to compare against")
    parser.add_argument("--max-mismatches", type=int, default=5)
    parser.add_argument("--config-json", help="nested config overrides: inline JSON or @path (e.g. '{\"completion\": {\"enabled\": true}}')")
    parser.add_argument("--allow-missing-images", action="store_true", help="accept a selection whose raw camera images were deleted (extraction reads no pixels)")
    args = parser.parse_args()

    overrides = {}
    if args.config_json:
        import json
        text = Path(args.config_json[1:]).read_text(encoding="utf-8") if args.config_json.startswith("@") else args.config_json
        overrides = json.loads(text)
    if args.allow_missing_images:
        overrides["allow_missing_images"] = True
    config = ActorExtractionConfig.from_overrides(overrides)
    raw = load_raw_scene(args.source_root, args.scene)
    instances, summary = extract_actors(raw, args.output, config)
    print("summary:", summary.to_dict())
    print(f"actors: {len(instances)}")
    if args.reference is None:
        return
    failed = False
    for report in compare_all(args.output, args.reference):
        print(report.summary())
        for mismatch in report.mismatches[: args.max_mismatches]:
            print("    ", mismatch)
        failed |= not report.ok
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
