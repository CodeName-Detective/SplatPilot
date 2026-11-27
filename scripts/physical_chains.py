#!/usr/bin/env python
"""Offline EXPERIMENTAL physical-vehicle association over an actor-extraction directory.

Reads ``car_3d_observations.json`` / ``car_tracklets_2d.json`` (plus segments,
candidates and selection for the mapping), grows world-space chains and writes
``physical_chains.json`` and ``physical_chains.md``.  Production outputs are
never modified.  Optionally compares the chains with a reference candidate
file (e.g. the historical Scene 1 ``poc_actor_candidates.json``) to report
merges and splits of known actors.

    python scripts/physical_chains.py --extraction <prepared_scene>/actor_extraction --out <dir> \\
        [--reference-candidates <poc_actor_candidates.json> --reference-ids 0,1,2,5,9]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.experimental.physical_chains import (  # noqa: E402
    PhysicalChainConfig, associate_physical_chains, chain_report, load_observation_nodes,
)
from splatpilot.datasets.kitscenes.preprocessing.metadata import write_json_atomic  # noqa: E402


def compare_with_reference(chains_report: dict, reference: Path, reference_ids: list[int]) -> dict:
    """For each reference candidate (by its observation keys) find the chains covering it."""
    candidates = json.loads(reference.read_text())
    key_to_chain: dict[tuple, int] = {}
    for chain in chains_report["chains"]:
        for node in chain["trajectory"]:
            key_to_chain[(node["frame"], node["camera"], node["seamseg_id"])] = chain["chain_id"]
    result = {"reference_actors": {}, "merges": [], "splits": []}
    chain_owner: dict[int, set] = {}
    for candidate in candidates:
        pid = candidate.get("poc_actor_id")
        if pid not in reference_ids:
            continue
        hits: dict[int, int] = {}
        missing = 0
        for o in candidate["observations"]:
            cid = key_to_chain.get((o["frame"], o["camera"], o["seamseg_id"]))
            if cid is None:
                missing += 1
            else:
                hits[cid] = hits.get(cid, 0) + 1
        result["reference_actors"][str(pid)] = {"observations": len(candidate["observations"]), "chains": hits, "unmatched_observations": missing}
        if len(hits) > 1:
            result["splits"].append({"reference_actor": pid, "chains": hits})
        for cid in hits:
            chain_owner.setdefault(cid, set()).add(pid)
    for cid, owners in chain_owner.items():
        chain = next(c for c in chains_report["chains"] if c["chain_id"] == cid)
        foreign = [n for n in chain["trajectory"] if (n["frame"], n["camera"], n["seamseg_id"]) not in {
            (o["frame"], o["camera"], o["seamseg_id"]) for c in candidates if c.get("poc_actor_id") in owners for o in c["observations"]}]
        if len(owners) > 1:
            result["merges"].append({"chain": cid, "reference_actors": sorted(owners), "nodes": chain["n_nodes"]})
        if foreign:
            result.setdefault("chains_with_extra_nodes", []).append({"chain": cid, "reference_actors": sorted(owners), "extra_nodes": len(foreign),
                                                                     "extra_frames": sorted({n["frame"] for n in foreign})[:20]})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extraction", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference-candidates", type=Path)
    parser.add_argument("--reference-ids", default="")
    parser.add_argument("--min-nodes", type=int, default=3, help="chains listed in the markdown table")
    parser.add_argument("--geometry-veto", action="store_true", help="apply the reliable-size conflict as a merge veto (default: evaluate only)")
    parser.add_argument("--v2", action="store_true", help="Physical Association V2: quality roles, anchor-only cannot-links, occupancy path for stationary vehicles")
    args = parser.parse_args()
    config = PhysicalChainConfig(geometry_veto=args.geometry_veto)
    diagnostics: dict = {}
    if args.v2:
        from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.experimental.physical_chains_v2 import (
            OccupancyConfig, QualityConfig, associate_v2, load_nodes_v2, report_v2,
        )

        quality, occupancy = QualityConfig(), OccupancyConfig()
        nodes, roles, points = load_nodes_v2(args.extraction, quality)
        chains = associate_v2(nodes, roles, points, config, quality, occupancy, diagnostics)
        report = report_v2(chains, nodes, roles, points, args.extraction, diagnostics, config, quality, occupancy)
    else:
        nodes = load_observation_nodes(args.extraction)
        chains = associate_physical_chains(nodes, config, diagnostics=diagnostics)
        report = chain_report(chains, args.extraction, config, diagnostics)
    report["n_nodes"] = len(nodes)
    if args.reference_candidates:
        ids = [int(v) for v in args.reference_ids.split(",") if v.strip()]
        report["reference_comparison"] = compare_with_reference(report, args.reference_candidates, ids)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.out / "physical_chains.json", report)
    write_json_atomic(args.out / "cannot_links.json", {"config": config.to_dict(), "count": len(report.get("cannot_links", [])), "links": report.get("cannot_links", [])})
    lines = [f"# Experimental physical chains ({len(nodes)} nodes -> {len(chains)} chains; {sum(c['n_nodes'] >= args.min_nodes for c in report['chains'])} with >= {args.min_nodes} nodes; "
             f"{len(report.get('cannot_links', []))} cannot-links; prevented merges {len(report.get('prevented_merges', []))}; geometry veto {'ON' if config.geometry_veto else 'evaluated only'})", "",
             "| chain | nodes | frames | gaps | cams | 2D tracks | candidates | actors | plaus | regime (med speed m/s, disp m) | reliable L/W (n, range) | cannot-link chains | conf |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in report["chains"]:
        if c["n_nodes"] < args.min_nodes:
            continue
        g = c["reliable_geometry"]; geo = "-" if g is None else f"{g['length']:.2f}/{g['width']:.2f} (n{g['n_reliable']}, {g['length_range'][0]:.1f}-{g['length_range'][1]:.1f})"
        m = c["motion"]
        lines.append(f"| {c['chain_id']} | {c['n_nodes']} | {c['frames'][0]}-{c['frames'][1]} | {len(c['gaps'])} | {','.join(x.replace('camera_ring_', '') for x in c['cameras'])} | {c['track_ids']} | {c['candidates']} | {c['actors']} | {c['n_plausible']} | {m['regime']} ({m['median_speed_m_s']}, {m['displacement_m']}) | {geo} | {c['cannot_link_chains']} | {c['confidence']} |")
    lines += ["", f"prevented merges: {report.get('prevented_merges') or 'none'}", f"reliable-size conflicts between temporally compatible final chains (hypothetical veto): {report.get('geometry_conflicts_between_final_chains') or 'none'}"]
    if report.get("version") == "v2":
        lines += ["", "## V2 quality statistics", "", f"roles: {report['role_counts']}; strong-geometry observations: {report['strong_geometry_observations']}",
                  f"cannot-links kept (anchor-anchor): {report['cannot_links_kept']}; discarded for low quality: {report['cannot_links_discarded_low_quality']}",
                  f"unassigned measurements: {len(report['unassigned'])}", "", "### Merges / refusals", ""] + [f"- {m}" for m in report["merges"]]
        lines += ["", "### Per-chain roles and occupancy", "", "| chain | anchors | support | removal-only | strong geometry L/W (n) | occupancy centroid / extent / cells |", "|---|---|---|---|---|---|"]
        for c in report["chains"]:
            if c["n_nodes"] < args.min_nodes:
                continue
            g = c.get("strong_geometry"); occ = c.get("occupancy")
            geo = "-" if not g else "%.2f/%.2f (n%d)" % (g["length"], g["width"], g["n"])
            occ_text = "-" if not occ else "%s / %s / %d" % (occ["centroid"], occ["extent_m"], occ["cells"])
            lines.append(f"| {c['chain_id']} | {c['roles']['IDENTITY_ANCHOR']} | {c['roles']['ASSOCIATION_SUPPORT']} | {c['roles']['REMOVAL_ONLY']} | {geo} | {occ_text} |")
        lines += ["", "### Removal-only examples", ""] + [f"- {e['key']}: pts {e['points']}, size {e['size']}, depth {e['depth']:.0f} m: {'; '.join(e['reasons'])}" for e in report["removal_only_examples"][:12]]
        lines += ["", "### Unassigned", ""] + ([f"- {u}" for u in report["unassigned"][:20]] or ["- none"])
    if "reference_comparison" in report:
        ref = report["reference_comparison"]
        lines += ["", "## Reference comparison", ""] + [f"- reference actor {k}: {v}" for k, v in ref["reference_actors"].items()]
        lines += [f"- merges (chain containing several reference actors): {ref['merges'] or 'none'}", f"- splits (reference actor spread over chains): {ref['splits'] or 'none'}",
                  f"- chains with nodes outside the reference actors: {ref.get('chains_with_extra_nodes', 'none')}"]
    (args.out / "physical_chains.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
