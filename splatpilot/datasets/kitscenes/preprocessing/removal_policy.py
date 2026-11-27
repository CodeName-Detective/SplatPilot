"""Motion-aware static-removal policy: evidence is generated motion-blindly, removal depends on physical-chain state.

Evidence layers (all preserved, none reduced): SeamSeg measured clusters, six-camera SegFormer B1 clusters, measured
inventory boxes, bounded interpolated boxes.  Every record is associated with a Physical Association V2 chain
(never with a raw 2D track id) and classified

    KNOWN_DYNAMIC  chain classified dynamic by the chain->actor handoff  -> removed (clusters, B1, trusted boxes, bounded interpolation)
    KNOWN_STATIC   chain classified static                              -> kept (LiDAR geometry stays in the static/ground clouds, no actor)
    UNKNOWN        no chain                                             -> configurable conservative policy (see UNKNOWN_POLICIES)

Association: measured clusters by node key (they *are* the V2 nodes); inventory boxes through the candidate labels of
the chains; B1 clusters by row overlap with a chain's measured cluster in the same frame, else by containment in the
chain's box at that frame (dynamic chains: completed trajectory, static chains: constant pose).  Provenance of every
decision is persisted (``removal_policy.json``) and the resulting per-frame plan can be fed to the cloud builders.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .actor_extraction.geometry import rotation_z
from .metadata import write_json_atomic

KNOWN_DYNAMIC = "known_dynamic"
KNOWN_STATIC = "known_static"
UNKNOWN = "unknown"
UNKNOWN_POLICIES = ("remove_all", "keep_all", "persistence_keep")
REMOVE = "remove"
KEEP = "keep"
POLICY_FILE = "removal_policy.json"
PLAN_FILE = "removal_plan.npz"


@dataclass(frozen=True)
class PolicyConfig:
    unknown_policy: str = "persistence_keep"
    row_overlap_min: float = 0.3         # B1 rows inside a chain's measured cluster rows (same frame) -> that chain
    box_margin_m: float = 0.6            # containment test against the chain box (geometry + margin)
    box_contain_min: float = 0.5         # fraction of B1 points inside the box
    persistence_cell_m: float = 0.5      # occupancy grid for the persistence test of unknown evidence
    persistence_min_frames: int = 10     # unknown evidence occupying the same cells in >= this many frames is treated as static
    persistence_overlap: float = 0.5     # fraction of a record's cells that must be occupied in another frame


@dataclass
class ChainState:
    chain_id: int
    motion_state: str                              # "dynamic" | "static"
    node_keys: set = field(default_factory=set)    # (frame, camera, seamseg_id) of its V2 nodes
    candidate_labels: set = field(default_factory=set)
    lwh: tuple = (4.5, 1.8, 1.5)
    poses: dict = field(default_factory=dict)      # frame -> (center xyz world0, yaw)
    duplicate_of: str | None = None

    @property
    def klass(self) -> str:
        return KNOWN_DYNAMIC if self.motion_state == "dynamic" else KNOWN_STATIC


def load_chain_states(v2_report: dict, chain_actors: dict) -> list[ChainState]:
    """Combine V2 identities (node keys, candidate labels) with the handoff's motion class, geometry and poses."""
    actors = {a["chain_id"]: a for a in chain_actors["actors"]}
    states = []
    for chain in v2_report["chains"]:
        actor = actors.get(chain["chain_id"])
        if actor is None:
            continue
        motion = actor["motion"]["state"]
        duplicate_of = actor.get("duplicate_of")
        if duplicate_of is not None:      # a duplicate fragment follows the identity it duplicates
            target = next(a for a in chain_actors["actors"] if a["actor_candidate_id"] == duplicate_of)
            motion = target["motion"]["state"]
        g = actor["geometry"]
        poses = {s["frame"]: (np.asarray(s["center"], float), float(s["yaw"])) for s in actor["states"]}
        if motion == "static" and poses:
            centre = np.median(np.array([p[0] for p in poses.values()]), axis=0); yaw = next(iter(poses.values()))[1]
            frames = chain["frames"]
            poses = {f: (centre, yaw) for f in range(int(frames[0]), int(frames[1]) + 1)}
        states.append(ChainState(
            chain_id=int(chain["chain_id"]), motion_state=motion,
            node_keys={(n["frame"], n["camera"], n["seamseg_id"]) for n in chain["trajectory"]},
            candidate_labels=set(chain["candidates"]), lwh=(g["length"], g["width"], g["height"]), poses=poses, duplicate_of=duplicate_of,
        ))
    return states


def inventory_label(actor: dict) -> str:
    """Label of an inventory actor in the form V2 uses for candidates: the poc id, or ``seg[...]`` of its segments."""
    if actor.get("poc_actor_id") is not None:
        return str(actor["poc_actor_id"])
    return f"seg{list(actor['component_segments'])}"


def points_in_pose_box(xyz_world0: np.ndarray, center: np.ndarray, yaw: float, lwh, margin: float) -> np.ndarray:
    R = rotation_z(yaw)
    local = (xyz_world0 - center) @ R          # world0 -> box frame
    half = np.asarray(lwh) / 2 + margin
    return (np.abs(local[:, 0]) <= half[0]) & (np.abs(local[:, 1]) <= half[1]) & (np.abs(local[:, 2]) <= half[2] + 0.5)


class RemovalPolicy:
    """Classifies evidence records and produces the per-frame removal plan."""

    def __init__(self, chains: list[ChainState], config: PolicyConfig = PolicyConfig()):
        if config.unknown_policy not in UNKNOWN_POLICIES:
            raise ValueError(f"unknown_policy must be one of {UNKNOWN_POLICIES}")
        self.config = config
        self.chains = chains
        self.by_node = {key: c for c in chains for key in c.node_keys}
        self.by_label = {label: c for c in chains for label in c.candidate_labels}
        self.decisions: list[dict] = []

    # ------------------------------------------------------------------ association
    def classify_measured(self, record: dict) -> tuple[str, ChainState | None]:
        chain = self.by_node.get((record["frame"], record["camera"], record["seamseg_id"]))
        return (chain.klass, chain) if chain is not None else (UNKNOWN, None)

    def classify_box_actor(self, actor: dict) -> tuple[str, ChainState | None]:
        chain = self.by_label.get(inventory_label(actor))
        return (chain.klass, chain) if chain is not None else (UNKNOWN, None)

    def classify_semantic(self, record: dict, rows: np.ndarray, xyz_world0: np.ndarray,
                          measured_rows_by_chain: dict[int, np.ndarray]) -> tuple[str, ChainState | None, str]:
        """``measured_rows_by_chain``: chain id -> measured cluster rows of that chain in this frame."""
        c = self.config
        best = None
        for cid, chain_rows in measured_rows_by_chain.items():
            if not len(chain_rows):
                continue
            overlap = np.isin(rows, chain_rows).mean()
            if overlap >= c.row_overlap_min and (best is None or overlap > best[0]):
                best = (overlap, cid)
        if best is not None:
            chain = next(ch for ch in self.chains if ch.chain_id == best[1])
            return chain.klass, chain, f"row_overlap {best[0]:.2f}"
        frame = int(record["frame"]); best = None
        for chain in self.chains:
            pose = chain.poses.get(frame)
            if pose is None:
                continue
            inside = points_in_pose_box(xyz_world0, pose[0], pose[1], chain.lwh, c.box_margin_m).mean()
            if inside >= c.box_contain_min and (best is None or inside > best[0]):
                best = (inside, chain)
        if best is not None:
            return best[1].klass, best[1], f"box_contain {best[0]:.2f}"
        return UNKNOWN, None, "no_chain"

    # ------------------------------------------------------------------ unknown policy
    @staticmethod
    def _cells(xyz: np.ndarray, cell: float) -> set:
        return set(map(tuple, np.floor(xyz[:, :2] / cell).astype(np.int64).tolist()))

    def persistence_keep_flags(self, unknown_records: list[dict]) -> dict[int, bool]:
        """``unknown_records``: [{"index", "frame", "xyz"}]; True = persistent (kept as static)."""
        c = self.config
        cells = {r["index"]: self._cells(r["xyz"], c.persistence_cell_m) for r in unknown_records}
        occupied_by_frame: dict[int, set] = {}
        for r in unknown_records:
            occupied_by_frame.setdefault(int(r["frame"]), set()).update(cells[r["index"]])
        flags = {}
        for r in unknown_records:
            own = cells[r["index"]]
            if not own:
                flags[r["index"]] = False
                continue
            frames = sum(1 for f, occ in occupied_by_frame.items() if f != int(r["frame"]) and len(own & occ) >= c.persistence_overlap * len(own))
            flags[r["index"]] = frames + 1 >= c.persistence_min_frames
        return flags

    def decide_unknown(self, persistent: bool | None) -> tuple[str, str]:
        p = self.config.unknown_policy
        if p == "remove_all":
            return REMOVE, "unknown:remove_all"
        if p == "keep_all":
            return KEEP, "unknown:keep_all"
        return (KEEP, "unknown:persistent_occupancy") if persistent else (REMOVE, "unknown:transient")

    def record(self, **decision) -> None:
        self.decisions.append(decision)


def plan_from_decisions(decisions: list[dict], n_rows_by_frame: dict[int, int]) -> dict:
    """Per-frame removal rows from the recorded decisions (kind measured/semantic carry ``rows``)."""
    measured: dict[int, list] = {}; semantic: dict[int, list] = {}
    for d in decisions:
        if d["decision"] != REMOVE or "rows" not in d:
            continue
        target = measured if d["kind"] == "measured_cluster" else semantic
        target.setdefault(int(d["frame"]), []).append(np.asarray(d["rows"], dtype=np.int64))
    return {"measured_rows": {f: np.unique(np.concatenate(v)) for f, v in measured.items()},
            "semantic_rows": {f: np.unique(np.concatenate(v)) for f, v in semantic.items()}}


def write_policy(directory: str | Path, decisions: list[dict], summary: dict) -> None:
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    slim = [{k: v for k, v in d.items() if k != "rows"} for d in decisions]
    write_json_atomic(directory / POLICY_FILE, {"version": 1, "summary": summary, "decisions": slim})


# ---------------------------------------------------------------------------------------------------------------------
# Production driver (shared by PREPARE and scripts/motion_aware_removal.py)
# ---------------------------------------------------------------------------------------------------------------------
REMOVAL_POLICY_DIRNAME = "removal_policy"
REMOVAL_POLICY_VERSION = "policy-1.0"


def apply_removal_policy(raw, extraction_dir: str | Path, semantic_evidence_dir: str | Path, chains: list[ChainState],
                         config: PolicyConfig = PolicyConfig(), *, progress=None) -> dict:
    """Classify every evidence record, apply the unknown policy and return the plan.

    Returns ``{"decisions", "plan" ({"measured_rows", "semantic_rows"} per frame), "boxes_kept" (instances mapping),
    "transient_rows" (per frame rows of unknown-transient evidence removed), "summary"}``.
    """
    from .actor_extraction.evidence import load_evidence
    from .actors import load_actor_annotations
    from .semantic_removal import load_semantic_evidence

    extraction_dir = Path(extraction_dir); semantic_evidence_dir = Path(semantic_evidence_dir)
    policy = RemovalPolicy(chains, config)
    m_index, m_arrays = load_evidence(extraction_dir)
    if (semantic_evidence_dir / "segformer_vehicle_clusters.json").is_file():
        s_index, s_arrays = load_semantic_evidence(semantic_evidence_dir)
    else:  # six-camera layer disabled: no semantic records, policy applies to clusters and boxes only
        s_index, s_arrays = {"records": []}, {"cluster_indices": np.zeros(0, np.int64)}
    instances = load_actor_annotations(extraction_dir / "static_removal_boxes.json")
    with open(extraction_dir / "car_3d_segments.json", encoding="utf-8") as handle:
        segment_keys = {int(seg["segment_id"]): [(o["frame"], o["camera"], o["seamseg_id"]) for o in seg["observations"]] for seg in json.load(handle)}
    measured_by_frame: dict[int, list] = {}
    for rec in m_index["records"]:
        rows = m_arrays["cluster_indices"][rec["cluster_offset"]: rec["cluster_offset"] + rec["n_cluster_points"]]
        measured_by_frame.setdefault(int(rec["frame"]), []).append((rec, rows))
    semantic_by_frame: dict[int, list] = {}
    for rec in s_index["records"]:
        rows = s_arrays["cluster_indices"][rec["cluster_offset"]: rec["cluster_offset"] + rec["n_cluster_points"]]
        semantic_by_frame.setdefault(int(rec["frame"]), []).append((rec, rows))
    T0i = np.linalg.inv(raw.ego_pose(raw.frame_indices[0]))
    classified = []   # (kind, frame, rec, rows, klass, chain_id, how)
    unknown_records = []
    for f in raw.frame_indices:
        T = raw.ego_pose(f); base = raw.lidar_points_base(f); world = (T[:3, :3] @ base.T).T + T[:3, 3]; w0 = (T0i[:3, :3] @ world.T).T + T0i[:3, 3]
        chain_rows: dict[int, list] = {}
        for rec, rows in measured_by_frame.get(f, []):
            klass, chain = policy.classify_measured(rec)
            if chain is not None:
                chain_rows.setdefault(chain.chain_id, []).append(rows)
            classified.append(("measured_cluster", f, rec, rows, klass, None if chain is None else chain.chain_id, "node_key"))
        merged_rows = {cid: np.unique(np.concatenate(v)) for cid, v in chain_rows.items()}
        for rec, rows in semantic_by_frame.get(f, []):
            klass, chain, how = policy.classify_semantic(rec, rows, w0[rows], merged_rows)
            classified.append(("segformer_vehicle_cluster", f, rec, rows, klass, None if chain is None else chain.chain_id, how))
        for i in range(len(classified) - len(measured_by_frame.get(f, [])) - len(semantic_by_frame.get(f, [])), len(classified)):
            if classified[i][4] == UNKNOWN:
                unknown_records.append({"index": i, "frame": f, "xyz": w0[classified[i][3]]})
        if progress is not None:
            progress(f"removal policy frame {f}: {len(measured_by_frame.get(f, []))} measured, {len(semantic_by_frame.get(f, []))} semantic records")
    persistent = policy.persistence_keep_flags(unknown_records) if unknown_records else {}
    decisions = []; transient_rows: dict[int, list] = {}
    for i, (kind, f, rec, rows, klass, cid, how) in enumerate(classified):
        if klass == KNOWN_DYNAMIC:
            decision, reason = REMOVE, "known_dynamic"
        elif klass == KNOWN_STATIC:
            decision, reason = KEEP, "known_static"
        else:
            decision, reason = policy.decide_unknown(persistent.get(i, False))
            if decision == REMOVE:
                transient_rows.setdefault(int(f), []).append(np.asarray(rows, np.int64))
        key = {"frame": int(f), "camera": rec["camera"], "seamseg_id": rec.get("seamseg_id"), "component_id": rec.get("component_id")}
        decisions.append({"kind": kind, **{k: v for k, v in key.items() if v is not None}, "klass": klass, "chain": cid, "association": how,
                          "decision": decision, "reason": reason, "n_points": int(len(rows)), "rows": rows})
    boxes_kept = {}; box_decisions = []
    for aid, actor in instances.items():
        klass, chain = policy.classify_box_actor(actor)
        if klass == KNOWN_DYNAMIC:
            decision, reason = REMOVE, "known_dynamic"
        elif klass == KNOWN_STATIC:
            decision, reason = KEEP, "known_static"
        elif config.unknown_policy == "remove_all":
            decision, reason = REMOVE, "unknown:remove_all"
        elif config.unknown_policy == "keep_all":
            decision, reason = KEEP, "unknown:keep_all"
        else:
            keys = {k for seg in actor["component_segments"] for k in segment_keys.get(int(seg), [])}
            own = [i for i, d in enumerate(classified) if d[0] == "measured_cluster" and (d[2]["frame"], d[2]["camera"], d[2]["seamseg_id"]) in keys]
            transient = sum(1 for i in own if not persistent.get(i, False))
            decision, reason = (REMOVE, "unknown:transient_clusters") if own and transient >= 0.5 * len(own) else (KEEP, "unknown:persistent_clusters")
        if decision == REMOVE:
            boxes_kept[aid] = actor
        box_decisions.append({"kind": "inventory_box_actor", "actor_id": aid, "label": inventory_label(actor), "klass": klass, "chain": None if chain is None else chain.chain_id,
                              "decision": decision, "reason": reason, "n_boxes": len(actor["frame_annotations"]["frame_idx"]),
                              "interpolated": sum(p != "measured" for p in actor["frame_annotations"].get("provenance", []))})
    plan = plan_from_decisions(decisions, {})
    counts: dict[str, dict] = {}
    for d in decisions:
        k = f"{d['kind']}|{d['klass']}|{d['decision']}"; counts.setdefault(k, {"records": 0, "points": 0}); counts[k]["records"] += 1; counts[k]["points"] += d["n_points"]
    summary = {
        "version": REMOVAL_POLICY_VERSION, "config": asdict(config), "chains": [{"chain_id": c.chain_id, "state": c.motion_state, "duplicate_of": c.duplicate_of, "nodes": len(c.node_keys)} for c in chains],
        "decisions_by_class": counts, "boxes": {"inventory_actors": len(instances), "active": len(boxes_kept), "by_decision": {d["reason"]: sum(1 for b in box_decisions if b["reason"] == d["reason"]) for d in box_decisions}},
        "unknown_records": len(unknown_records), "unknown_persistent": int(sum(persistent.values())) if persistent else 0,
        "transient_rows_removed": int(sum(len(np.unique(np.concatenate(v))) for v in transient_rows.values())) if transient_rows else 0,
        "measured_rows_removed": int(sum(len(v) for v in plan["measured_rows"].values())), "semantic_rows_removed": int(sum(len(v) for v in plan["semantic_rows"].values())),
    }
    return {"decisions": decisions + box_decisions, "plan": plan, "boxes_kept": boxes_kept, "transient_rows": {f: np.unique(np.concatenate(v)) for f, v in transient_rows.items()}, "summary": summary}


def write_plan(directory: str | Path, result: dict) -> None:
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    write_policy(directory, result["decisions"], result["summary"])
    arrays = {f"measured__f{f:03d}": r for f, r in result["plan"]["measured_rows"].items()}
    arrays.update({f"semantic__f{f:03d}": r for f, r in result["plan"]["semantic_rows"].items()})
    arrays.update({f"transient__f{f:03d}": r for f, r in result["transient_rows"].items()})
    temporary = directory / f".{PLAN_FILE}.tmp"
    with open(temporary, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(directory / PLAN_FILE)


def load_plan(directory: str | Path) -> dict:
    directory = Path(directory)
    with open(directory / POLICY_FILE, encoding="utf-8") as handle:
        policy = json.load(handle)
    if policy.get("summary", {}).get("version") != REMOVAL_POLICY_VERSION:
        raise ValueError(f"{directory}: unsupported removal policy version")
    out = {"measured_rows": {}, "semantic_rows": {}, "transient_rows": {}, "summary": policy["summary"]}
    with np.load(directory / PLAN_FILE) as data:
        for key in data.files:
            kind, frame = key.split("__f"); out[{"measured": "measured_rows", "semantic": "semantic_rows", "transient": "transient_rows"}[kind]][int(frame)] = data[key]
    return out
