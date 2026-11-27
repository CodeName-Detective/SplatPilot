"""Production wrapper of the frozen Physical Association V2 (``actor_extraction/experimental/physical_chains_v2.py``).

The historical actor reconstruction (``actor_extraction/``: 2D tracks, 3D observations, candidates, inventory,
training-ready actors) stays untouched as the forensic/regression layer.  This stage consumes its 3D observations and
measured clusters and writes the physical identity layer::

    physical_association/chains.json          V2 report (chains with trajectories, roles, occupancy, merges, unassigned)
    physical_association/observations.json    every observation node with its quality role and reasons
    physical_association/cannot_links.json    anchor-anchor cannot-links with quality provenance
    physical_association/quality_summary.json role counts, strong geometry, versions, configuration, input identity

No threshold of V2 is changed here; the configuration objects are the frozen defaults.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .actor_extraction.experimental.physical_chains import PhysicalChainConfig
from .actor_extraction.experimental.physical_chains_v2 import OccupancyConfig, QualityConfig, associate_v2, load_nodes_v2, report_v2
from .metadata import write_json_atomic

PHYSICAL_ASSOCIATION_DIRNAME = "physical_association"
PHYSICAL_ASSOCIATION_VERSION = "v2.0"   # frozen Physical Association V2 as validated on Scenes 1/2/3/3b
CHAINS_NAME = "chains.json"
OBSERVATIONS_NAME = "observations.json"
CANNOT_LINKS_NAME = "cannot_links.json"
QUALITY_SUMMARY_NAME = "quality_summary.json"
INPUT_FILES = ("car_3d_observations.json", "measured_clusters.json", "measured_clusters.npz", "car_tracklets_2d.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def association_config() -> dict:
    return {
        "version": PHYSICAL_ASSOCIATION_VERSION,
        "chain": asdict(PhysicalChainConfig()),
        "quality": QualityConfig().to_dict(),
        "occupancy": OccupancyConfig().to_dict(),
    }


def run_physical_association(extraction_dir: str | Path, out_dir: str | Path, *, generation_hint: str | None = None) -> dict:
    """Run frozen V2 on the historical observations and write the four artifacts; returns the quality summary."""
    extraction_dir = Path(extraction_dir); out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    config = PhysicalChainConfig(); quality = QualityConfig(); occupancy = OccupancyConfig()
    diagnostics: dict = {}
    nodes, roles, points = load_nodes_v2(extraction_dir, quality)
    chains = associate_v2(nodes, roles, points, config, quality, occupancy, diagnostics)
    report = report_v2(chains, nodes, roles, points, extraction_dir, diagnostics, config, quality, occupancy)
    identity = {name: _sha256(extraction_dir / name) for name in INPUT_FILES if (extraction_dir / name).is_file()}
    report["algorithm"] = association_config()
    report["input_identity"] = identity
    write_json_atomic(out_dir / CHAINS_NAME, report)
    observations = []
    for node in sorted(nodes, key=lambda n: n.key):
        q = roles[node.key]
        observations.append({
            "frame": int(node.frame), "camera": node.camera, "seamseg_id": int(node.seamseg_id), "track_id": int(node.track_id),
            "role": q.role, "reasons": list(q.reasons), "strong_geometry": bool(q.strong_geometry), "truncated": bool(q.truncated),
            "center_world0": [float(v) for v in node.center_world0], "size": [float(v) for v in node.size], "plausible": bool(node.plausible),
            "cluster_points": int(node.cluster_points), "cluster_depth": float(node.cluster_depth), "yaw_world0": float(node.yaw_world0),
        })
    write_json_atomic(out_dir / OBSERVATIONS_NAME, {"version": PHYSICAL_ASSOCIATION_VERSION, "count": len(observations), "observations": observations})
    write_json_atomic(out_dir / CANNOT_LINKS_NAME, {"version": PHYSICAL_ASSOCIATION_VERSION, "count": len(report.get("cannot_links", [])),
                                                    "kept": report.get("cannot_links_kept"), "discarded_low_quality": report.get("cannot_links_discarded_low_quality"),
                                                    "links": report.get("cannot_links", [])})
    summary = {
        "version": PHYSICAL_ASSOCIATION_VERSION, "algorithm": report["algorithm"], "input_identity": identity, "prepare_generation_hint": generation_hint,
        "nodes": len(nodes), "chains": len(report["chains"]), "chains_ge_3_nodes": sum(c["n_nodes"] >= 3 for c in report["chains"]),
        "role_counts": report.get("role_counts"), "strong_geometry_observations": report.get("strong_geometry_observations"),
        "cannot_links_kept": report.get("cannot_links_kept"), "cannot_links_discarded_low_quality": report.get("cannot_links_discarded_low_quality"),
        "unassigned": len(report.get("unassigned", [])), "merges": len(report.get("merges", [])), "prevented_merges": len(report.get("prevented_merges", [])),
    }
    write_json_atomic(out_dir / QUALITY_SUMMARY_NAME, summary)
    return summary


def load_chains_report(directory: str | Path) -> dict:
    with open(Path(directory) / CHAINS_NAME, encoding="utf-8") as handle:
        report = json.load(handle)
    if report.get("version") != "v2" or report.get("algorithm", {}).get("version") != PHYSICAL_ASSOCIATION_VERSION:
        raise ValueError(f"{directory}: unsupported physical association report")
    return report
