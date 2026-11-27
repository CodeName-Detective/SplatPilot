#!/usr/bin/env python3
"""Build or resume a portable SplatPilot renderer asset (same as ``splatpilot build``)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from splatpilot.build.cli_args import add_build_arguments, run_build


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or resume a portable SplatPilot renderer asset")
    add_build_arguments(parser, default_build_root=_REPO_ROOT / "RENDERER_BUILDS")
    args = parser.parse_args()
    raise SystemExit(run_build(args, parser))


if __name__ == "__main__":
    main()
