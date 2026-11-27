#!/usr/bin/env python3
"""OFFLINE motion-aware static removal: classify every evidence record by its V2 chain state, apply the removal policy,
rebuild the static/ground clouds into a shadow directory and report restoration / ghost metrics.  Production PREPARE is
not modified (it still applies all evidence motion-blindly).

Example:
  python scripts/motion_aware_removal.py --source-root RAW --scene SCENE --prepared PREPARED_WITH_B1 \
      --v2 physical_chains.json --chain-actors chain_actors.json --out OUT [--unknown-policy persistence_keep] \
      [--build-clouds] [--ghost-box x0,x1,y0,y1,z0,z1] [--ghost-poc ID]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from splatpilot.datasets.kitscenes.preprocessing import load_raw_scene  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing import removal_policy as rp  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.evidence import load_evidence  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.actors import load_actor_annotations, removal_boxes_by_frame  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.ground import build_ground  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.lidar import build_static_point_cloud  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.metadata import group_frames_by_raw_index, read_metadata  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.projection import assign_best_view  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.raw import points_in_box  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.removal import dynamic_removal_mask  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.semantic_removal import SEMANTIC_EVIDENCE_DIRNAME, load_semantic_evidence  # noqa: E402

VEH = (13, 14, 15)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-root", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--prepared", required=True)
    ap.add_argument("--v2", required=True); ap.add_argument("--chain-actors", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--unknown-policy", default="persistence_keep", choices=rp.UNKNOWN_POLICIES); ap.add_argument("--build-clouds", action="store_true")
    ap.add_argument("--ghost-box", default=None); ap.add_argument("--ghost-poc", default=None); ap.add_argument("--static-chains", default=None, help="comma list of chain ids to report restoration for")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True); prepared = Path(args.prepared)
    raw = load_raw_scene(args.source_root, args.scene); meta = read_metadata(prepared); entries_by_frame = group_frames_by_raw_index(meta["frames"])
    T0 = raw.ego_pose(raw.frame_indices[0]); T0i = np.linalg.inv(T0); T_w2h = raw.world_to_hugsim()
    chains = rp.load_chain_states(json.load(open(args.v2)), json.load(open(args.chain_actors)))
    policies = {p: rp.RemovalPolicy(chains, rp.PolicyConfig(unknown_policy=p)) for p in rp.UNKNOWN_POLICIES}
    chosen = policies[args.unknown_policy]
    # ---- evidence
    m_index, m_arrays = load_evidence(prepared / "actor_extraction"); s_index, s_arrays = load_semantic_evidence(prepared / SEMANTIC_EVIDENCE_DIRNAME)
    instances = load_actor_annotations(prepared / "actor_extraction" / "static_removal_boxes.json")
    measured_by_frame: dict[int, list] = {}
    for rec in m_index["records"]:
        rows = m_arrays["cluster_indices"][rec["cluster_offset"]: rec["cluster_offset"] + rec["n_cluster_points"]]
        measured_by_frame.setdefault(int(rec["frame"]), []).append((rec, rows))
    semantic_by_frame: dict[int, list] = {}
    for rec in s_index["records"]:
        rows = s_arrays["cluster_indices"][rec["cluster_offset"]: rec["cluster_offset"] + rec["n_cluster_points"]]
        semantic_by_frame.setdefault(int(rec["frame"]), []).append((rec, rows))
    # ---- boxes: classify per inventory actor
    box_class = {}
    for aid, actor in instances.items():
        klass, chain = chosen.classify_box_actor(actor); box_class[aid] = (klass, None if chain is None else chain.chain_id)
        chosen.record(kind="inventory_box_actor", actor_id=aid, label=rp.inventory_label(actor), klass=klass, chain=None if chain is None else chain.chain_id,
                      decision=rp.REMOVE if klass == rp.KNOWN_DYNAMIC else (rp.KEEP if klass == rp.KNOWN_STATIC else "unknown_policy"),
                      n_boxes=len(actor["frame_annotations"]["frame_idx"]), interpolated=sum(p != "measured" for p in actor["frame_annotations"].get("provenance", [])))
    segment_keys = {int(seg["segment_id"]): [(o["frame"], o["camera"], o["seamseg_id"]) for o in seg["observations"]] for seg in json.load(open(prepared / "actor_extraction" / "car_3d_segments.json"))}
    # ---- pass 1: classify clusters, collect unknown records with world0 points for the persistence test
    decisions_kind = []  # (kind, frame, rec, rows, klass, chain_id, how)
    unknown_records = []; xyz_cache = {}
    for f in raw.frame_indices:
        T = raw.ego_pose(f); base = raw.lidar_points_base(f); world = (T[:3, :3] @ base.T).T + T[:3, 3]; w0 = (T0i[:3, :3] @ world.T).T + T0i[:3, 3]
        xyz_cache[f] = (base, world, w0)
        chain_rows = {}
        for rec, rows in measured_by_frame.get(f, []):
            klass, chain = chosen.classify_measured(rec)
            cid = None if chain is None else chain.chain_id
            if chain is not None:
                chain_rows.setdefault(cid, []).append(rows)
            decisions_kind.append(("measured_cluster", f, rec, rows, klass, cid, "node_key"))
        chain_rows = {cid: np.unique(np.concatenate(v)) for cid, v in chain_rows.items()}
        for rec, rows in semantic_by_frame.get(f, []):
            klass, chain, how = chosen.classify_semantic(rec, rows, w0[rows], chain_rows)
            decisions_kind.append(("segformer_vehicle_cluster", f, rec, rows, klass, None if chain is None else chain.chain_id, how))
    for i, (kind, f, rec, rows, klass, cid, how) in enumerate(decisions_kind):
        if klass == rp.UNKNOWN:
            unknown_records.append({"index": i, "frame": f, "xyz": xyz_cache[f][2][rows]})
    persistent = chosen.persistence_keep_flags(unknown_records) if unknown_records else {}
    # ---- decisions per policy (cheap): rows to remove per frame
    def plan_for(policy: rp.RemovalPolicy):
        decisions = []
        for i, (kind, f, rec, rows, klass, cid, how) in enumerate(decisions_kind):
            if klass == rp.KNOWN_DYNAMIC:
                decision, reason = rp.REMOVE, "known_dynamic"
            elif klass == rp.KNOWN_STATIC:
                decision, reason = rp.KEEP, "known_static"
            else:
                decision, reason = policy.decide_unknown(persistent.get(i, False))
            key = {"frame": int(f), "camera": rec["camera"], "seamseg_id": rec.get("seamseg_id"), "component_id": rec.get("component_id")}
            decisions.append({"kind": kind, **{k: v for k, v in key.items() if v is not None}, "klass": klass, "chain": cid, "association": how, "decision": decision, "reason": reason,
                              "n_points": int(len(rows)), "rows": rows})
        # boxes: dynamic actors keep their boxes active, static actors lose them, unknown actors follow the policy applied to
        # their OWN measured clusters (an unknown inventory actor's segments -> observation keys -> persistence flags)
        boxes_kept = {}
        for aid, actor in instances.items():
            klass, cid = box_class[aid]
            if klass == rp.KNOWN_DYNAMIC:
                boxes_kept[aid] = actor
            elif klass == rp.UNKNOWN:
                if policy.config.unknown_policy == "remove_all":
                    boxes_kept[aid] = actor
                elif policy.config.unknown_policy == "persistence_keep":
                    keys = {k for seg in actor["component_segments"] for k in segment_keys.get(int(seg), [])}
                    own = [i for i, d in enumerate(decisions_kind) if d[0] == "measured_cluster" and (d[2]["frame"], d[2]["camera"], d[2]["seamseg_id"]) in keys]
                    transient = sum(1 for i in own if not persistent.get(i, False))
                    if own and transient >= 0.5 * len(own):
                        boxes_kept[aid] = actor
        return decisions, boxes_kept
    plans = {p: plan_for(pol) for p, pol in policies.items()}
    # ---- evaluate every policy against the current (motion-blind) removal
    results = {}
    static_ids = {c.chain_id for c in chains if c.motion_state == "static"}
    ghost_box = None if args.ghost_box is None else np.array([float(v) for v in args.ghost_box.split(",")])
    ghost_boxes = None
    if args.ghost_poc is not None:
        g = next(v for v in instances.values() if str(v.get("poc_actor_id")) == str(args.ghost_poc)); fa = g["frame_annotations"]
        ghost_boxes = {int(f): (np.asarray(T), np.asarray(sz)) for f, T, sz in zip(fa["frame_idx"], fa["obj_to_world"], fa["box_size"])}
    all_boxes = removal_boxes_by_frame(instances, raw.frame_indices)
    m_rows_all = {f: np.unique(np.concatenate([r for _, r in v])) for f, v in measured_by_frame.items()}
    s_rows_all = {f: np.unique(np.concatenate([r for _, r in v])) for f, v in semantic_by_frame.items()}
    for pname, (decisions, boxes_kept) in plans.items():
        plan = rp.plan_from_decisions(decisions, {}); boxes_by_frame = removal_boxes_by_frame(boxes_kept, raw.frame_indices)
        tot = {"current_removed": 0, "policy_removed": 0, "restored": 0, "newly_removed": 0, "retained_current": 0, "retained_policy": 0, "raw": 0}
        comp_restored = {"vehicle": 0, "road_sidewalk": 0, "other": 0}; ghost = {"raw": 0, "current": 0, "policy": 0}; static_restored = {cid: 0 for cid in static_ids}
        for f in raw.frame_indices:
            base, world, w0 = xyz_cache[f]
            cur, _ = dynamic_removal_mask(world, all_boxes[f], m_rows_all.get(f), s_rows_all.get(f))
            pol, _ = dynamic_removal_mask(world, boxes_by_frame[f], plan["measured_rows"].get(f), plan["semantic_rows"].get(f))
            tot["raw"] += len(base); tot["current_removed"] += int(cur.sum()); tot["policy_removed"] += int(pol.sum()); tot["restored"] += int((cur & ~pol).sum()); tot["newly_removed"] += int((pol & ~cur).sum())
            xyz_h = (T_w2h[:3, :3] @ world.T).T + T_w2h[:3, 3]; _, sem, seen = assign_best_view(xyz_h, entries_by_frame[f], prepared); ok = seen & (sem > 1) & (sem < 19)
            tot["retained_current"] += int((~cur & ok).sum()); tot["retained_policy"] += int((~pol & ok).sum())
            r = sem[cur & ~pol]; comp_restored["vehicle"] += int(np.isin(r, VEH).sum()); comp_restored["road_sidewalk"] += int(np.isin(r, (0, 1)).sum()); comp_restored["other"] += int(len(r) - np.isin(r, VEH).sum() - np.isin(r, (0, 1)).sum())
            for d in decisions:
                if d["frame"] == f and d["klass"] == rp.KNOWN_STATIC and d["chain"] in static_restored:
                    static_restored[d["chain"]] += int(cur[d["rows"]].sum())
            if ghost_box is not None:
                m = (w0[:, 0] >= ghost_box[0]) & (w0[:, 0] <= ghost_box[1]) & (w0[:, 1] >= ghost_box[2]) & (w0[:, 1] <= ghost_box[3]) & (w0[:, 2] >= ghost_box[4]) & (w0[:, 2] <= ghost_box[5])
                ghost["raw"] += int(m.sum()); ghost["current"] += int((m & cur).sum()); ghost["policy"] += int((m & pol).sum())
            if ghost_boxes is not None and f in ghost_boxes:
                Tg, szg = ghost_boxes[f]; m = points_in_box(world, Tg, szg); ghost["raw"] += int(m.sum()); ghost["current"] += int((m & cur).sum()); ghost["policy"] += int((m & pol).sum())
        counts = {}
        for d in decisions:
            k = (d["kind"], d["klass"], d["decision"]); counts.setdefault(k, [0, 0]); counts[k][0] += 1; counts[k][1] += d["n_points"]
        results[pname] = {"totals": tot, "restored_composition": comp_restored, "static_chain_points_restored": static_restored,
                          "ghost": {**ghost, "current_residual": ghost["raw"] - ghost["current"], "policy_residual": ghost["raw"] - ghost["policy"]} if (ghost_box is not None or ghost_boxes is not None) else None,
                          "decisions": {f"{k[0]}|{k[1]}|{k[2]}": {"records": v[0], "points": v[1]} for k, v in sorted(counts.items())},
                          "boxes": {"inventory_actors": len(instances), "kept_active": len(boxes_kept), "by_class": {c: sum(1 for v in box_class.values() if v[0] == c) for c in (rp.KNOWN_DYNAMIC, rp.KNOWN_STATIC, rp.UNKNOWN)}}}
    decisions, boxes_kept = plans[args.unknown_policy]
    summary = {"scene": args.scene, "unknown_policy": args.unknown_policy, "chains": [{"chain_id": c.chain_id, "state": c.motion_state, "duplicate_of": c.duplicate_of, "nodes": len(c.node_keys), "labels": sorted(c.candidate_labels)} for c in chains],
               "unknown_records": len(unknown_records), "unknown_persistent": int(sum(persistent.values())) if persistent else 0, "policy_comparison": results, "box_actor_classes": box_class}
    rp.write_policy(out, chosen.decisions + [{k: v for k, v in d.items()} for d in decisions], summary)
    plan = rp.plan_from_decisions(decisions, {})
    np.savez_compressed(out / rp.PLAN_FILE, **{f"measured__f{f:03d}": r for f, r in plan["measured_rows"].items()}, **{f"semantic__f{f:03d}": r for f, r in plan["semantic_rows"].items()})
    json.dump({k: v for k, v in summary.items()}, open(out / "motion_aware_removal.json", "w"), indent=1)
    print(json.dumps({"scene": args.scene, "policy_comparison": {p: {"totals": r["totals"], "restored_composition": r["restored_composition"], "static_chain_points_restored": r["static_chain_points_restored"], "ghost": r["ghost"], "boxes": r["boxes"]} for p, r in results.items()}, "decisions_chosen": results[args.unknown_policy]["decisions"], "unknown_records": len(unknown_records), "unknown_persistent": summary["unknown_persistent"]}, indent=1))
    if args.build_clouds:
        shadow = out / "shadow_scene"; shadow.mkdir(exist_ok=True)
        for name in ("images", "semantics", "meta_data.json"):
            link = shadow / name
            if not link.exists():
                os.symlink(prepared / name, link)
        settings = json.load(open(prepared / "preparation_manifest.json"))["identity"]["settings"]
        boxes_kept_instances = boxes_kept
        stats_l = build_static_point_cloud(raw, shadow, meta, boxes_kept_instances, total=settings["lidar_total"], seed=settings["lidar_seed"], cluster_rows=plan["measured_rows"], semantic_rows=plan["semantic_rows"])
        stats_g = build_ground(raw, shadow, meta, boxes_kept_instances, total=settings["ground_total"], seed=settings["ground_seed"], cluster_rows=plan["measured_rows"], semantic_rows=plan["semantic_rows"])
        json.dump({"lidar": stats_l, "ground": stats_g}, open(out / "shadow_build_stats.json", "w"), indent=1)
        print("shadow clouds built:", {k: stats_l[k] for k in ("raw", "dynamic_removed", "retained_before_sample", "sampled")}, "ground", {k: stats_g[k] for k in ("dynamic_removed", "sampled")})


if __name__ == "__main__":
    main()
