#!/usr/bin/env python3
"""OFFLINE physical-chain -> actor candidate handoff (experimental; diagnostics only, writes nothing into the prepared scene).

Example:
  python scripts/chain_actors.py --source-root RAW --scene SCENE --prepared PREPARED --v2 physical_chains.json --out OUT \
      [--mask-frames all|f,f,...] [--mask-cameras front_right_camera,front_camera]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from splatpilot.datasets.kitscenes.preprocessing import load_raw_scene  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.experimental.chain_actors import (  # noqa: E402
    ChainActorBuilder, HandoffConfig, box_corners, project_hull, refine_with_semantics,
)
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.geometry import world0_from_frame  # noqa: E402
from splatpilot.datasets.kitscenes.preprocessing.metadata import group_frames_by_raw_index, read_metadata, semantic_path_for  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-root", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--prepared", required=True)
    ap.add_argument("--v2", required=True, help="physical_chains.json of the frozen V2 run"); ap.add_argument("--out", required=True)
    ap.add_argument("--mask-frames", default="all"); ap.add_argument("--mask-cameras", default="all")
    ap.add_argument("--semantic-evidence", default=None, help="prepared scene holding removal_evidence/ (six-camera clusters) for footprint refinement")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True); prepared = Path(args.prepared)
    raw = load_raw_scene(args.source_root, args.scene); meta = read_metadata(prepared); entries_by_frame = group_frames_by_raw_index(meta["frames"])
    T0 = raw.ego_pose(raw.frame_indices[0]); T_w2h = raw.world_to_hugsim()
    ego_heading = {}
    for f in raw.frame_indices:
        R = world0_from_frame(T0, raw.ego_pose(f))[:3, :3]; ego_heading[f] = float(math.atan2(R[1, 0], R[0, 0]))
    image_size_of = {cam: (int(cal["resolution"]["height"]), int(cal["resolution"]["width"])) for cam, cal in raw.calibration.items() if isinstance(cal, dict) and "resolution" in cal}
    report = json.load(open(args.v2))
    builder = ChainActorBuilder(prepared / "actor_extraction", report, image_size_of)
    actors = builder.build(ego_heading, range(raw.frame_indices[0], raw.frame_indices[-1] + 1))
    if args.semantic_evidence:
        from splatpilot.datasets.kitscenes.preprocessing.semantic_removal import SEMANTIC_EVIDENCE_DIRNAME, semantic_cluster_rows_by_frame
        srows = semantic_cluster_rows_by_frame(Path(args.semantic_evidence) / SEMANTIC_EVIDENCE_DIRNAME)
        T0i = np.linalg.inv(T0); sem_pts = {}
        for f, rows in srows.items():
            T = raw.ego_pose(f); base = raw.lidar_points_base(f)[rows]; world = (T[:3, :3] @ base.T).T + T[:3, 3]; sem_pts[f] = (T0i[:3, :3] @ world.T).T + T0i[:3, 3]
        for a in actors:
            if a["motion"]["state"] == "dynamic":
                builder.refine_geometry_with_semantic_footprint(a, sem_pts)
    dynamic = [a for a in actors if a["motion"]["state"] == "dynamic" and a["duplicate_of"] is None]
    duplicates = [a for a in actors if a["duplicate_of"] is not None]
    # ---- six-camera masks (diagnostics only)
    cameras = sorted({e["rgb_path"].split("/")[-2] for e in meta["frames"]}) if args.mask_cameras == "all" else args.mask_cameras.split(",")
    frames = list(raw.frame_indices) if args.mask_frames == "all" else [int(x) for x in args.mask_frames.split(",")]
    mask_dir = out / "actor_masks"; mask_dir.mkdir(exist_ok=True)
    coverage = {a["actor_candidate_id"]: {"frames_with_mask": 0, "camera_frames_with_mask": 0, "hull_only": 0, "hull_and_semantics": 0, "mask_pixels": 0,
                                          "exclude_camera_frames": 0, "exclude_pixels": 0, "supervise_camera_frames": 0, "supervise_pixels": 0, "supervise_empty_hull_only": 0} for a in dynamic}
    import cv2
    union_stats = {}
    T0i = np.linalg.inv(T0)
    EXCL_DILATE = 3   # px, conservative growth of M_static_exclude
    for cam in cameras:
        packed_actors = {}; packed_excl = {}; packed_sup = {}; union_frames = {}; excl_union_frames = {}; sup_union_frames = {}
        per_frame_excl: dict[int, dict] = {}
        for f in frames:
            entry = next(e for e in entries_by_frame[f] if e["rgb_path"].split("/")[-2] == cam)
            semantic = np.load(semantic_path_for(prepared, entry["rgb_path"])); H, W = semantic.shape
            veh = np.isin(semantic, (13, 14, 15)); _, comps = cv2.connectedComponents(veh.astype(np.uint8), connectivity=8)
            union = np.zeros((H, W), bool); any_actor = False; sup_masks = {}
            for a in dynamic:
                state = next((s for s in a["states"] if s["frame"] == f), None)
                if state is None:
                    continue
                g = a["geometry"]; corners0 = box_corners(state["center"], state["yaw"], (g["length"], g["width"], g["height"]))
                corners_world = (T0[:3, :3] @ corners0.T).T + T0[:3, 3]; corners_h = (T_w2h[:3, :3] @ corners_world.T).T + T_w2h[:3, 3]
                hull = project_hull(corners_h, entry)
                if hull is None or not hull.any():
                    continue
                mask, how = refine_with_semantics(hull, semantic, builder.config)
                packed_actors.setdefault(a["actor_candidate_id"], {})[f] = np.packbits(mask)
                union |= mask; any_actor = True
                cov = coverage[a["actor_candidate_id"]]; cov["camera_frames_with_mask"] += 1; cov["mask_pixels"] += int(mask.sum()); cov["hull_only" if how != "hull_and_semantics" else "hull_and_semantics"] += 1
                # M_static_exclude (broad): hull + every SegFormer vehicle component overlapping the hull by >= 30 %, dilated
                ids = np.unique(comps[hull & veh]); ids = ids[ids > 0]
                comp_mask = np.zeros((H, W), bool)
                for cid in ids:
                    cm = comps == cid
                    if (cm & hull).sum() >= 0.3 * cm.sum():
                        comp_mask |= cm
                excl = cv2.dilate((hull | comp_mask).astype(np.uint8), np.ones((2 * EXCL_DILATE + 1,) * 2, np.uint8)).astype(bool)
                per_frame_excl.setdefault(a["actor_candidate_id"], {})[f] = excl
                # M_actor_supervise (tight): hull ∩ vehicle semantics, only when the semantics support the hull (no hull-only positives)
                sup = (hull & veh) if how == "hull_and_semantics" else np.zeros((H, W), bool)
                sup_masks[a["actor_candidate_id"]] = sup
            # pixels claimed by two actors are ambiguous: removed from every supervise mask
            if len(sup_masks) > 1:
                stack = np.stack(list(sup_masks.values())); ambiguous = stack.sum(0) > 1
                for aid in sup_masks:
                    sup_masks[aid] &= ~ambiguous
            sup_union = np.zeros((H, W), bool)
            for aid, sup in sup_masks.items():
                cov = coverage[aid]
                if sup.any():
                    packed_sup.setdefault(aid, {})[f] = np.packbits(sup); cov["supervise_camera_frames"] += 1; cov["supervise_pixels"] += int(sup.sum()); sup_union |= sup
                else:
                    cov["supervise_empty_hull_only"] += 1
            if any_actor:
                union_frames[f] = np.packbits(union); sup_union_frames[f] = np.packbits(sup_union)
        # temporal continuity of M_static_exclude: union with the same actor's exclusion in the neighbouring frames
        for aid, by_f in per_frame_excl.items():
            for f, excl in by_f.items():
                grown = excl.copy()
                for g in (f - 1, f + 1):
                    if g in by_f:
                        grown |= by_f[g]
                packed_excl.setdefault(aid, {})[f] = np.packbits(grown)
                coverage[aid]["exclude_camera_frames"] += 1; coverage[aid]["exclude_pixels"] += int(grown.sum())
                excl_union_frames[f] = excl_union_frames.get(f, np.zeros(grown.shape, bool)) | grown
        np.savez_compressed(mask_dir / f"{cam}.npz", **{f"{aid}__f{f:03d}": arr for aid, d in packed_actors.items() for f, arr in d.items()},
                            **{f"{aid}__exclude__f{f:03d}": arr for aid, d in packed_excl.items() for f, arr in d.items()},
                            **{f"{aid}__supervise__f{f:03d}": arr for aid, d in packed_sup.items() for f, arr in d.items()},
                            **{f"dynamic_union__f{f:03d}": arr for f, arr in union_frames.items()},
                            **{f"static_exclude_union__f{f:03d}": np.packbits(m) for f, m in excl_union_frames.items()},
                            **{f"actor_supervise_union__f{f:03d}": arr for f, arr in sup_union_frames.items()}, shape=np.array([H, W]))
        union_stats[cam] = {"frames_with_dynamic_union": len(union_frames), "frames_with_static_exclude": len(excl_union_frames), "frames_with_actor_supervise": len(sup_union_frames), "frames_evaluated": len(frames),
                            "static_exclude_pixels": int(sum(m.sum() for m in excl_union_frames.values())), "actor_supervise_pixels": int(sum(np.unpackbits(a)[:H * W].sum() for a in sup_union_frames.values()))}
    for a in dynamic:
        frames_with = set()
        for cam in cameras:
            with np.load(mask_dir / f"{cam}.npz") as z:
                frames_with |= {int(k.split("__f")[1]) for k in z.files if k.startswith(a["actor_candidate_id"] + "__f")}
        coverage[a["actor_candidate_id"]]["frames_with_mask"] = len(frames_with)
    summary = {
        "scene": args.scene, "config": vars(HandoffConfig()) if not hasattr(HandoffConfig(), "__dataclass_fields__") else {k: getattr(HandoffConfig(), k) for k in HandoffConfig.__dataclass_fields__},
        "physical_chains": len(actors), "static_chains": sum(a["motion"]["state"] == "static" for a in actors), "dynamic_chains": len(dynamic),
        "duplicate_fragments": {a["actor_candidate_id"]: a["duplicate_of"] for a in duplicates}, "insufficient_evidence_chains": sum(a["motion"]["evidence"] == "insufficient" for a in actors),
        "subcategories": {s: sum(a["motion"]["subcategory"] == s for a in actors) for s in sorted({a["motion"]["subcategory"] for a in actors})},
        "pose_frames_total": sum(a["pose_frames"] for a in dynamic), "measured_frames_total": sum(a["measured_frames"] for a in dynamic),
        "completion_totals": {k: sum(a["completion"].get(k, 0) for a in dynamic) for k in ("interpolated", "stationary_hold", "backfilled", "unfilled_gap_frames")},
        "geometry_confidence": {c: sum(a["geometry"]["confidence"] == c for a in actors) for c in ("high", "medium", "low", "prior")},
        "mask_coverage": coverage, "dynamic_union": union_stats, "mask_cameras": cameras, "mask_frames": len(frames),
        "mask_definitions": {"M_static_exclude": "projected box hull ∪ SegFormer vehicle components overlapping the hull by >= 30 %, dilated 3 px, ∪ the same actor's mask in frames f-1/f+1",
                             "M_actor_supervise": "projected box hull ∩ SegFormer vehicle pixels, only when >= 25 % of the hull is vehicle (hull-only frames give no positive supervision); pixels claimed by two actors removed"},
    }
    json.dump({"summary": summary, "actors": actors}, open(out / "chain_actors.json", "w"), indent=1)
    lines = [f"# Chain -> actor handoff (offline) {args.scene}", "", f"chains {summary['physical_chains']}: dynamic {summary['dynamic_chains']}, static {summary['static_chains']}; subcategories {summary['subcategories']}",
             f"dynamic pose frames {summary['pose_frames_total']} (measured {summary['measured_frames_total']}, completion {summary['completion_totals']}); geometry confidence {summary['geometry_confidence']}", "",
             "| actor | chain | tracks | state | subcategory | evidence | disp m | drift bound m | best seg m | frames | measured | interp/hold/backfill/unfilled | L x W x H (n_rel, conf, source) | yaw sources | max yaw step deg | mask frames (cam-frames) |", "|" + "---|" * 16]
    for a in actors:
        m = a["motion"]; g = a["geometry"]; c = a["completion"]; cov = coverage.get(a["actor_candidate_id"], {})
        state = m["state"] if a["duplicate_of"] is None else f"duplicate of {a['duplicate_of']}"
        lines.append(f"| {a['actor_candidate_id']} | {a['chain_id']} | {a['v2_tracks']} | {state} | {m['subcategory']} | {m['evidence']} | {m['net_displacement_m']} | {m['drift_bound_m']} | {m['best_sustained_segment_m']} | {a['frame_range']} | {a['measured_frames']} | {c.get('interpolated',0)}/{c.get('stationary_hold',0)}/{c.get('backfilled',0)}/{c.get('unfilled_gap_frames',0)} | {g['length']} x {g['width']} x {g['height']} ({g['n_reliable']}, {g['confidence']}, {g['source']}) | {a['yaw_sources']} | {a['max_yaw_step_deg']} | {cov.get('frames_with_mask','-')} ({cov.get('camera_frames_with_mask','-')}) |")
    (out / "chain_actors.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
