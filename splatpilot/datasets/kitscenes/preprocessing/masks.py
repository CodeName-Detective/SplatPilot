"""Production RGB training masks (``masks/<camera>/<frame>.npz`` + ``masks/manifest.json``).

Two masks per converted camera view, with the validated definitions (offline handoff report):

* ``static_exclude`` (M_static_exclude, broad): for every dynamic physical actor the projected box hull ∪ the SegFormer
  vehicle components overlapping the hull by >= 30 %, dilated 3 px, ∪ the same actor's mask in frames f-1 / f+1; plus
  the pixels of removal-only transient evidence (unknown LiDAR clusters removed by the policy): the vehicle components
  they hit and a dilated footprint of their projections.  Pixels in this mask never train the static Gaussians.
* ``actor_supervise`` (M_actor_supervise, tight): projected hull ∩ SegFormer vehicle pixels, only when >= 25 % of the
  hull is vehicle (hull-only frames give no positive supervision); pixels claimed by two actors are removed; transient
  evidence never enters it.  ``actor_index`` (uint8) records which actor owns each supervise pixel (0 = none).

Storage: bit-packed booleans per view (~30 KB per camera-frame at downsample 8), portable (relative paths only).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .actor_extraction.experimental.chain_actors import HandoffConfig, box_corners, project_hull
from .metadata import group_frames_by_raw_index, semantic_path_for, write_json_atomic
from .semantic_removal import project_to_entry

MASKS_DIRNAME = "masks"
MASKS_MANIFEST_NAME = "manifest.json"
MASK_VERSION = 1
VEHICLE_CLASSES = (13, 14, 15)


@dataclass(frozen=True)
class MaskConfig:
    component_overlap_min: float = 0.3      # vehicle component joins M_static_exclude when this fraction of it lies in the hull
    exclude_dilate_px: int = 3
    temporal_neighbours: int = 1            # frames f-1 / f+1 of the same actor join M_static_exclude
    supervise_min_semantic_fraction: float = 0.25  # hull-only below this: no positive actor supervision
    transient_min_hits: int = 5             # LiDAR hits needed before a vehicle component is excluded as transient
    transient_dilate_px: int = 5            # footprint dilation of transient hits


def _pack(mask: np.ndarray) -> np.ndarray:
    return np.packbits(mask.astype(bool).ravel())


def unpack_mask(packed: np.ndarray, shape) -> np.ndarray:
    h, w = int(shape[0]), int(shape[1])
    return np.unpackbits(packed)[: h * w].reshape(h, w).astype(bool)


def mask_path_for(scene_root: str | Path, rgb_path: str) -> Path:
    relative = Path(rgb_path)
    return Path(scene_root) / MASKS_DIRNAME / relative.parent.name / f"{relative.stem}.npz"


def load_view_masks(scene_root: str | Path, rgb_path: str) -> dict | None:
    path = mask_path_for(scene_root, rgb_path)
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        shape = data["shape"]
        return {"static_exclude": unpack_mask(data["static_exclude"], shape), "actor_supervise": unpack_mask(data["actor_supervise"], shape),
                "actor_index": data["actor_index"], "actors": json.loads(str(data["actors"]))}


def build_scene_masks(scene_root: str | Path, meta: dict, raw, actors: list[dict], transient_points_h_by_frame: dict[int, np.ndarray],
                      config: MaskConfig = MaskConfig(), *, handoff: HandoffConfig = HandoffConfig(), progress=None) -> dict:
    """Write one npz per camera view and the manifest; returns the manifest payload.

    ``actors``: physical actors with ``hugsim_actor`` flag, ``geometry`` and ``states`` (frame, center world0, yaw).
    ``transient_points_h_by_frame``: HUGSIM-frame xyz of LiDAR points removed as unknown-transient in that frame.
    """
    scene_root = Path(scene_root); frame_entries = group_frames_by_raw_index(meta["frames"])
    T0 = raw.ego_pose(raw.frame_indices[0]); T_w2h = raw.world_to_hugsim()
    dynamic = [a for a in actors if a.get("hugsim_actor")]
    state_of = {a["persistent_actor_id"]: {s["frame"]: s for s in a["states"]} for a in dynamic}
    actor_ids = [a["persistent_actor_id"] for a in dynamic]
    stats = {"views": 0, "views_with_exclude": 0, "views_with_supervise": 0, "exclude_pixels": 0, "supervise_pixels": 0, "transient_exclude_pixels": 0,
             "hull_only_actor_views": 0, "actor_views": 0}
    per_actor = {aid: {"exclude_views": 0, "supervise_views": 0, "hull_only_views": 0, "exclude_pixels": 0, "supervise_pixels": 0} for aid in actor_ids}
    kernel_ex = np.ones((2 * config.exclude_dilate_px + 1,) * 2, np.uint8); kernel_tr = np.ones((2 * config.transient_dilate_px + 1,) * 2, np.uint8)
    cameras = sorted({Path(e["rgb_path"]).parent.name for e in meta["frames"]})
    for camera in cameras:
        base_exclude: dict[int, dict[str, np.ndarray]] = {}; supervise: dict[int, dict[str, np.ndarray]] = {}; transient: dict[int, np.ndarray] = {}; shapes: dict[int, tuple] = {}
        entries = {f: next(e for e in frame_entries[f] if Path(e["rgb_path"]).parent.name == camera) for f in frame_entries}
        for f, entry in entries.items():
            semantic = np.load(semantic_path_for(scene_root, entry["rgb_path"])); H, W = semantic.shape; shapes[f] = (H, W)
            vehicle = np.isin(semantic, VEHICLE_CLASSES); _, comps = cv2.connectedComponents(vehicle.astype(np.uint8), connectivity=8)
            base_exclude[f] = {}; sup_masks = {}
            for a in dynamic:
                s = state_of[a["persistent_actor_id"]].get(f)
                if s is None:
                    continue
                g = a["geometry"]; corners0 = box_corners(s["center"], s["yaw"], (g["length"], g["width"], g["height"]))
                corners_w = (T0[:3, :3] @ corners0.T).T + T0[:3, 3]; corners_h = (T_w2h[:3, :3] @ corners_w.T).T + T_w2h[:3, 3]
                hull = project_hull(corners_h, entry)
                if hull is None or not hull.any():
                    continue
                ids = np.unique(comps[hull & vehicle]); ids = ids[ids > 0]; comp_mask = np.zeros((H, W), bool)
                for cid in ids:
                    cm = comps == cid
                    if (cm & hull).sum() >= config.component_overlap_min * cm.sum():
                        comp_mask |= cm
                base_exclude[f][a["persistent_actor_id"]] = cv2.dilate((hull | comp_mask).astype(np.uint8), kernel_ex).astype(bool)
                semantic_fraction = (hull & vehicle).sum() / max(1, hull.sum())
                sup_masks[a["persistent_actor_id"]] = (hull & vehicle) if semantic_fraction >= config.supervise_min_semantic_fraction else np.zeros((H, W), bool)
                per_actor[a["persistent_actor_id"]]["hull_only_views"] += int(semantic_fraction < config.supervise_min_semantic_fraction)
                stats["actor_views"] += 1; stats["hull_only_actor_views"] += int(semantic_fraction < config.supervise_min_semantic_fraction)
            if len(sup_masks) > 1:
                ambiguous = np.stack(list(sup_masks.values())).sum(0) > 1
                for aid in sup_masks:
                    sup_masks[aid] &= ~ambiguous
            supervise[f] = sup_masks
            # removal-only transient evidence -> exclusion only
            tr = np.zeros((H, W), bool); pts = transient_points_h_by_frame.get(f)
            if pts is not None and len(pts):
                u, v, depth, valid = project_to_entry(entry, pts)
                if valid.any():
                    hit = np.zeros((H, W), np.uint8); hit[v[valid], u[valid]] = 1
                    ids, counts = np.unique(comps[v[valid], u[valid]], return_counts=True)
                    for cid, n in zip(ids, counts):
                        if cid > 0 and n >= config.transient_min_hits:
                            tr |= comps == cid
                    tr |= cv2.dilate(hit, kernel_tr).astype(bool)
            transient[f] = tr
        for f, entry in entries.items():
            H, W = shapes[f]; exclude = np.zeros((H, W), bool)
            for aid, m in base_exclude[f].items():
                grown = m.copy()
                for g in range(f - config.temporal_neighbours, f + config.temporal_neighbours + 1):
                    if g != f and g in base_exclude and aid in base_exclude[g] and base_exclude[g][aid].shape == m.shape:
                        grown |= base_exclude[g][aid]
                exclude |= grown; per_actor[aid]["exclude_views"] += 1; per_actor[aid]["exclude_pixels"] += int(grown.sum())
            exclude |= transient[f]
            sup = np.zeros((H, W), bool); index = np.zeros((H, W), np.uint8); present = []
            for aid, m in supervise[f].items():
                if m.any():
                    present.append(aid); index[m] = len(present); sup |= m
                    per_actor[aid]["supervise_views"] += 1; per_actor[aid]["supervise_pixels"] += int(m.sum())
            path = mask_path_for(scene_root, entry["rgb_path"]); path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.tmp")
            with open(temporary, "wb") as handle:
                np.savez_compressed(handle, static_exclude=_pack(exclude), actor_supervise=_pack(sup), actor_index=index, actors=np.array(json.dumps(present)), shape=np.array([H, W], np.int32))
            temporary.replace(path)
            stats["views"] += 1; stats["views_with_exclude"] += int(exclude.any()); stats["views_with_supervise"] += int(sup.any())
            stats["exclude_pixels"] += int(exclude.sum()); stats["supervise_pixels"] += int(sup.sum()); stats["transient_exclude_pixels"] += int((transient[f] & ~np.logical_or.reduce([np.zeros((H, W), bool)] + list(base_exclude[f].values()))).sum())
            if progress is not None:
                progress(f"masks {camera} frame {f}: exclude {int(exclude.sum())} supervise {int(sup.sum())}")
    manifest = {
        "version": MASK_VERSION, "config": asdict(config), "definitions": {
            "static_exclude": "projected box hull ∪ SegFormer vehicle components overlapping the hull by >= 30 %, dilated 3 px, ∪ same actor in frames f±1, ∪ removal-only transient evidence footprint",
            "actor_supervise": "projected box hull ∩ SegFormer vehicle pixels when >= 25 % of the hull is vehicle; pixels claimed by two actors removed; transient evidence never included"},
        "encoding": "static_exclude/actor_supervise: np.packbits(bool HxW); actor_index: uint8 HxW, 0 = none, k = actors[k-1]; shape: [H, W]",
        "layout": "masks/<camera>/<frame>.npz", "actors": actor_ids, "per_actor": per_actor, "stats": stats, "cameras": cameras,
    }
    write_json_atomic(scene_root / MASKS_DIRNAME / MASKS_MANIFEST_NAME, manifest)
    return manifest
