"""EXPERIMENTAL world-space association of per-frame 3D measurements into physical vehicles.

Purpose: answer whether persistent *physical* vehicles can be recovered when
SeamSeg instance ids and 2D track ids switch.  This runs offline on the
artifacts of an extraction (``car_3d_observations.json`` and
``car_tracklets_2d.json``) and never changes production outputs.

Model.  Every accepted 3D observation is a node (frame, camera, 2D track id,
world0 centre, cluster depth/size, PCA box with its plausibility).  Chains are
grown frame by frame: each active chain predicts its position with a constant
velocity fitted to its recent nodes, every (chain, node) pair gets a cost from
the position residual against a gap-dependent gate and from the velocity
implied by the jump against an acceleration gate, and a global assignment per
frame (Hungarian) picks the pairing.  The 2D track id, a reliable size and a
reliable heading are *cues* that lower or raise the cost; none of them is an
identity.  Unmatched nodes start chains; chains idle longer than the maximum
gap are closed.  A second pass merges chains that are mutually consistent
fragments of one trajectory (duplicate hypotheses spawned by a second camera's
partial view or by a single node outside the one-step gate).

The constants are physical (centroid jitter of partial LiDAR views, vehicle
acceleration limits at 10 Hz) and were not tuned against the historical
Scene 1 actor ids.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

FRAME_DT = 0.1  # KITScenes frame period in seconds (10 Hz reference timeline)


@dataclass(frozen=True)
class PhysicalChainConfig:
    max_gap_frames: int = 10           # a chain stays matchable for one second without a measurement
    position_sigma_m: float = 1.5      # centroid jitter of a partial-view LiDAR cluster (rear face <-> full side)
    position_growth_m_per_frame: float = 0.8  # unmodelled motion per frame of gap (8 m/s velocity error)
    velocity_gate_m_s: float = 5.0     # tolerated change of speed vector between consecutive measurements
    velocity_growth_m_s_per_frame: float = 1.0  # + per frame of gap
    velocity_window: int = 5           # nodes used for the constant-velocity fit
    same_frame_merge_m: float = 1.0    # two cameras measuring the same vehicle in one frame
    track_cue_factor: float = 0.6      # cost multiplier when the node continues a 2D track already in the chain
    size_cue_penalty: float = 0.6      # added when both sizes are reliable and differ by more than the tolerances
    size_tolerance_m: tuple[float, float] = (1.0, 0.6)  # length, width
    yaw_cue_penalty: float = 0.6       # added when both headings are reliable and differ by more than yaw_tolerance
    yaw_tolerance_deg: float = 45.0
    min_speed_for_yaw_m_s: float = 1.0
    merge_fragments: bool = True       # second pass merging interleaved duplicate hypotheses of one vehicle
    co_observation_m: float = 2.5      # two partial views (front/rear camera) of one vehicle in the same frame
    # cannot-link: simultaneous (or one frame apart) measurements too far apart for one vehicle
    cannot_link_separation_m: float = 4.0        # half a vehicle length + centroid jitter, conservative
    cannot_link_max_speed_m_s: float = 30.0      # extra separation allowed per frame of offset for the |df| = 1 rule
    cannot_link_frame_offset: int = 1
    # reliable geometry (strong identity evidence) and the hypothetical merge veto built on it
    reliable_min_points: int = 300
    reliable_max_axis_ratio: float = 0.5
    reliable_max_depth_m: float = 30.0
    reliable_min_nodes: int = 3
    reliable_max_spread_m: float = 0.6           # inter-quartile range of the reliable lengths of one chain
    geometry_conflict_length_m: float = 1.5
    geometry_conflict_width_m: float = 0.6
    geometry_veto: bool = False                  # apply the reliable-size conflict as a merge veto (evaluated, off)
    # motion regimes (median speed over consecutive measurements)
    moving_speed_m_s: float = 2.0
    stationary_speed_m_s: float = 0.5
    min_chain_nodes: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ObservationNode:
    frame: int
    camera: str
    track_id: int
    seamseg_id: int
    center_world0: np.ndarray        # (3,)
    cluster_depth: float
    cluster_points: int
    size: np.ndarray | None          # [L, W, H] when a box exists
    plausible: bool
    yaw_world0: float | None
    yaw_reliable: bool
    raw: dict = field(default_factory=dict)

    @property
    def key(self) -> tuple[int, str, int]:
        return (self.frame, self.camera, self.seamseg_id)


@dataclass
class PhysicalChain:
    chain_id: int
    nodes: list[ObservationNode] = field(default_factory=list)

    # ---- state -----------------------------------------------------------
    @property
    def frames(self) -> list[int]:
        return sorted({n.frame for n in self.nodes})

    @property
    def last_frame(self) -> int:
        return self.nodes[-1].frame

    def position(self, frame: int | None = None) -> np.ndarray:
        """Mean xy of the nodes at the last (or given) frame."""
        frame = self.last_frame if frame is None else frame
        pts = [n.center_world0[:2] for n in self.nodes if n.frame == frame]
        return np.mean(pts, axis=0)

    def velocity(self, config: PhysicalChainConfig) -> tuple[np.ndarray, bool]:
        """Constant-velocity fit (m/s) over the last ``velocity_window`` frames; ``(v, reliable)``."""
        frames = self.frames[-config.velocity_window:]
        if len(frames) < 2:
            return np.zeros(2), False
        t = np.array([f * FRAME_DT for f in frames])
        p = np.array([self.position(f) for f in frames])
        span = t[-1] - t[0]
        if span <= 0:
            return np.zeros(2), False
        vx = np.polyfit(t, p[:, 0], 1)[0]
        vy = np.polyfit(t, p[:, 1], 1)[0]
        return np.array([vx, vy]), True

    def reliable_size(self) -> np.ndarray | None:
        sizes = [n.size for n in self.nodes if n.plausible and n.size is not None]
        return np.median(np.array(sizes), axis=0) if sizes else None

    def track_ids(self) -> set[int]:
        return {n.track_id for n in self.nodes}

    def predict(self, frame: int, config: PhysicalChainConfig) -> tuple[np.ndarray, np.ndarray, bool]:
        v, reliable = self.velocity(config)
        dt = (frame - self.last_frame) * FRAME_DT
        return self.position() + v * dt, v, reliable


def _yaw_difference(a: float, b: float) -> float:
    d = (a - b + np.pi / 2) % np.pi - np.pi / 2
    return abs(float(d))


def pair_cost(chain: PhysicalChain, node: ObservationNode, config: PhysicalChainConfig) -> float | None:
    """Association cost (lower is better) or ``None`` when the pair is inadmissible."""
    gap = node.frame - chain.last_frame
    if gap <= 0 or gap > config.max_gap_frames:
        return None
    predicted, v_est, v_reliable = chain.predict(node.frame, config)
    residual = float(np.linalg.norm(node.center_world0[:2] - predicted))
    position_gate = config.position_sigma_m + config.position_growth_m_per_frame * gap
    if residual > position_gate:
        return None
    cost = residual / position_gate
    implied = (node.center_world0[:2] - chain.position()) / (gap * FRAME_DT)
    if v_reliable:
        # measurement noise propagates into the implied velocity as sigma / dt: at one frame a 1 m centroid
        # jitter is a 10 m/s velocity error, so the gate carries that term explicitly
        velocity_gate = config.velocity_gate_m_s + config.velocity_growth_m_s_per_frame * gap + config.position_sigma_m / (gap * FRAME_DT)
        dv = float(np.linalg.norm(implied - v_est))
        if dv > velocity_gate:
            return None
        cost += dv / velocity_gate
    # cues: 2D track continuity lowers, contradicting reliable size / heading raises the cost
    if node.track_id in chain.track_ids():
        cost *= config.track_cue_factor
    chain_size = chain.reliable_size()
    if chain_size is not None and node.plausible and node.size is not None:
        if abs(node.size[0] - chain_size[0]) > config.size_tolerance_m[0] or abs(node.size[1] - chain_size[1]) > config.size_tolerance_m[1]:
            cost += config.size_cue_penalty
    if node.yaw_reliable and node.yaw_world0 is not None and v_reliable and np.linalg.norm(v_est) >= config.min_speed_for_yaw_m_s:
        heading = float(np.arctan2(v_est[1], v_est[0]))
        if np.degrees(_yaw_difference(node.yaw_world0, heading)) > config.yaw_tolerance_deg:
            cost += config.yaw_cue_penalty
    return cost


def _group_same_frame(nodes: list[ObservationNode], config: PhysicalChainConfig) -> list[list[ObservationNode]]:
    """Merge nodes of one frame that lie within ``same_frame_merge_m`` (two cameras, one vehicle)."""
    groups: list[list[ObservationNode]] = []
    for node in sorted(nodes, key=lambda n: (n.camera, n.seamseg_id)):
        for group in groups:
            if node.camera != group[0].camera and np.linalg.norm(node.center_world0[:2] - group[0].center_world0[:2]) <= config.same_frame_merge_m:
                group.append(node)
                break
        else:
            groups.append([node])
    return groups


@dataclass(frozen=True)
class CannotLink:
    """Two measurements that cannot belong to one physical vehicle (with the reason)."""

    node_a: tuple[int, str, int]
    node_b: tuple[int, str, int]
    frame_offset: int
    separation_m: float
    rule: str

    def to_dict(self) -> dict:
        return {"node_a": list(self.node_a), "node_b": list(self.node_b), "frame_offset": self.frame_offset,
                "separation_m": round(self.separation_m, 3), "rule": self.rule}


def build_cannot_links(nodes: list[ObservationNode], config: PhysicalChainConfig) -> list[CannotLink]:
    """Negative constraints from simultaneous (or one-frame-apart) spatially distinct measurements.

    Same frame: centre separation above ``cannot_link_separation_m`` (a vehicle
    seen by two cameras yields centroids at most about half a length apart).
    One frame apart: separation above that plus what a vehicle can cover at
    ``cannot_link_max_speed_m_s`` in one frame.  Conservative by design.
    """
    by_frame: dict[int, list[ObservationNode]] = {}
    for node in nodes:
        by_frame.setdefault(node.frame, []).append(node)
    links: list[CannotLink] = []
    frames = sorted(by_frame)
    for frame in frames:
        for offset in range(0, config.cannot_link_frame_offset + 1):
            other = by_frame.get(frame + offset)
            if not other:
                continue
            limit = config.cannot_link_separation_m + config.cannot_link_max_speed_m_s * FRAME_DT * offset
            rule = "simultaneous_distinct_centres" if offset == 0 else "adjacent_frame_unreachable"
            for a in by_frame[frame]:
                for b in other:
                    if offset == 0 and (a.camera, a.seamseg_id) >= (b.camera, b.seamseg_id):
                        continue
                    separation = float(np.linalg.norm(a.center_world0[:2] - b.center_world0[:2]))
                    if separation > limit:
                        links.append(CannotLink(a.key, b.key, offset, separation, rule))
    return links


class CannotLinkIndex:
    def __init__(self, links: list[CannotLink]) -> None:
        self.by_node: dict[tuple, set[tuple]] = {}
        self.links = links
        for link in links:
            self.by_node.setdefault(link.node_a, set()).add(link.node_b)
            self.by_node.setdefault(link.node_b, set()).add(link.node_a)

    def conflicts(self, a: PhysicalChain, b: PhysicalChain) -> list[tuple[tuple, tuple]]:
        b_keys = {n.key for n in b.nodes}
        found = []
        for node in a.nodes:
            for other in self.by_node.get(node.key, ()):
                if other in b_keys:
                    found.append((node.key, other))
        return found

    def internal_violations(self, chain: PhysicalChain) -> int:
        keys = {n.key for n in chain.nodes}
        return sum(1 for node in chain.nodes for other in self.by_node.get(node.key, ()) if other in keys) // 2


def reliable_dimension(node: ObservationNode, config: PhysicalChainConfig) -> bool:
    """A PCA box is strong identity evidence only when the cluster is dense, well oriented, near and plausible.

    Partial LiDAR views (rear face only, far range) underestimate length badly; such boxes are usually
    implausible already, and the remaining ones are excluded by the point-count and depth conditions.
    """
    if node.size is None or not node.plausible:
        return False
    ratio = float(node.raw.get("axis_ratio", 0.0)) if node.raw.get("axis_ratio") is not None else 0.0
    return node.cluster_points >= config.reliable_min_points and ratio <= config.reliable_max_axis_ratio and node.cluster_depth <= config.reliable_max_depth_m


def reliable_geometry(chain: PhysicalChain, config: PhysicalChainConfig) -> dict | None:
    """Median reliable length/width of a chain when enough temporally consistent reliable boxes exist."""
    sizes = np.array([n.size for n in chain.nodes if reliable_dimension(n, config)])
    if len(sizes) < config.reliable_min_nodes:
        return None
    q25, q75 = np.percentile(sizes[:, 0], [25, 75])
    if q75 - q25 > config.reliable_max_spread_m:
        return None
    return {"length": float(np.median(sizes[:, 0])), "width": float(np.median(sizes[:, 1])), "height": float(np.median(sizes[:, 2])),
            "n_reliable": int(len(sizes)), "length_range": [float(sizes[:, 0].min()), float(sizes[:, 0].max())]}


def geometry_conflict(a: PhysicalChain, b: PhysicalChain, config: PhysicalChainConfig) -> dict | None:
    ga, gb = reliable_geometry(a, config), reliable_geometry(b, config)
    if ga is None or gb is None:
        return None
    dl, dw = abs(ga["length"] - gb["length"]), abs(ga["width"] - gb["width"])
    if dl > config.geometry_conflict_length_m or dw > config.geometry_conflict_width_m:
        return {"delta_length_m": round(dl, 2), "delta_width_m": round(dw, 2), "a": ga, "b": gb}
    return None


def motion_regime(chain: PhysicalChain, config: PhysicalChainConfig) -> dict:
    """Median speed over consecutive measurements (<= 2 frames apart) and the displacement -> regime label."""
    frames = chain.frames
    speeds = []
    for f0, f1 in zip(frames, frames[1:]):
        if f1 - f0 <= 2:
            speeds.append(float(np.linalg.norm(chain.position(f1) - chain.position(f0)) / ((f1 - f0) * FRAME_DT)))
    median = float(np.median(speeds)) if speeds else 0.0
    displacement = float(np.linalg.norm(chain.position(frames[-1]) - chain.position(frames[0])))
    if median >= config.moving_speed_m_s and displacement >= 2.0:
        label = "moving"
    elif median >= config.stationary_speed_m_s and displacement >= 1.0:
        label = "slow_queued"
    else:
        label = "stationary"
    return {"regime": label, "median_speed_m_s": round(median, 2), "displacement_m": round(displacement, 2)}


def _interpolated_position(chain: PhysicalChain, frame: int, config: PhysicalChainConfig) -> tuple[np.ndarray, float] | None:
    """Chain position at ``frame`` (interpolated between neighbouring frames, extrapolated at the ends) and the gap used."""
    frames = chain.frames
    before = [f for f in frames if f < frame]
    after = [f for f in frames if f > frame]
    if before and after:
        f0, f1 = before[-1], after[0]
        p0, p1 = chain.position(f0), chain.position(f1)
        alpha = (frame - f0) / (f1 - f0)
        return p0 + alpha * (p1 - p0), float(min(frame - f0, f1 - frame))
    anchor = before[-1] if before else after[0]
    gap = abs(frame - anchor)
    if gap > config.max_gap_frames:
        return None
    window = [f for f in frames if abs(f - anchor) < config.velocity_window] or [anchor]
    if len(window) >= 2:
        t = np.array([f * FRAME_DT for f in window])
        p = np.array([chain.position(f) for f in window])
        v = np.array([np.polyfit(t, p[:, 0], 1)[0], np.polyfit(t, p[:, 1], 1)[0]])
    else:
        v = np.zeros(2)
    return chain.position(anchor) + v * (frame - anchor) * FRAME_DT, float(gap)


def _chains_compatible(a: PhysicalChain, b: PhysicalChain, config: PhysicalChainConfig) -> bool:
    """``b`` is a fragment of ``a``: every ``b`` frame fits ``a``'s trajectory within the position gate.

    Frames shared by both chains are allowed only when the two measurements
    are close enough to be two partial views of one vehicle
    (``co_observation_m``).
    """
    a_frames = set(a.frames)
    lo, hi = min(a_frames) - config.max_gap_frames, max(a_frames) + config.max_gap_frames
    tested = 0
    for frame in b.frames:
        if frame < lo or frame > hi:
            continue  # beyond a's temporal reach: constrained by the symmetric check from b's side
        tested += 1
        pb = b.position(frame)
        if frame in a_frames:
            if np.linalg.norm(pb - a.position(frame)) > config.co_observation_m:
                return False
            continue
        estimate = _interpolated_position(a, frame, config)
        if estimate is None:
            return False
        pa, gap = estimate
        if np.linalg.norm(pb - pa) > config.position_sigma_m + config.position_growth_m_per_frame * gap:
            return False
    return tested > 0


def merge_fragmented_chains(
    chains: list[PhysicalChain], config: PhysicalChainConfig, cannot: "CannotLinkIndex | None" = None, log: list[dict] | None = None,
) -> list[PhysicalChain]:
    """Second pass: merge chains that are mutually consistent fragments of one trajectory.

    The per-frame assignment can spawn a duplicate hypothesis for a vehicle
    (a second camera's partial view, or a node just outside the one-step gate)
    that then competes for the following measurements, interleaving two chains
    over one vehicle.  Two chains are merged when each is a fragment of the
    other in the sense of :func:`_chains_compatible`, no cannot-link exists
    between their measurements and (when ``geometry_veto`` is on) their reliable
    sizes do not conflict; the check is repeated until no pair merges.  Every
    prevented merge is appended to ``log`` with its reason.
    """
    chains = [PhysicalChain(c.chain_id, list(c.nodes)) for c in chains]
    merged = True
    while merged:
        merged = False
        chains.sort(key=lambda c: (-len(c.nodes), c.chain_id))
        for i in range(len(chains)):
            for j in range(i + 1, len(chains)):
                a, b = chains[i], chains[j]
                if min(b.frames) - max(a.frames) > config.max_gap_frames or min(a.frames) - max(b.frames) > config.max_gap_frames:
                    continue  # no temporal contact
                if not (_chains_compatible(a, b, config) and _chains_compatible(b, a, config)):
                    continue
                conflicts = cannot.conflicts(a, b) if cannot is not None else []
                if conflicts:
                    if log is not None:
                        log.append({"chains": [a.chain_id, b.chain_id], "reason": "cannot_link", "examples": [list(map(list, c)) for c in conflicts[:3]], "count": len(conflicts)})
                    continue
                conflict = geometry_conflict(a, b, config)
                if conflict is not None:
                    if log is not None:
                        log.append({"chains": [a.chain_id, b.chain_id], "reason": "reliable_geometry_conflict", "applied": config.geometry_veto, **conflict})
                    if config.geometry_veto:
                        continue
                a.nodes.extend(b.nodes)
                a.nodes.sort(key=lambda n: (n.frame, n.camera, n.seamseg_id))
                del chains[j]
                merged = True
                break
            if merged:
                break
    for index, chain in enumerate(chains):
        chain.chain_id = index
    return chains


def associate_physical_chains(
    nodes: list[ObservationNode], config: PhysicalChainConfig = PhysicalChainConfig(), *, diagnostics: dict | None = None,
) -> list[PhysicalChain]:
    """Grow chains frame by frame with a global per-frame assignment, then merge duplicate fragments.

    ``diagnostics`` (optional dict) receives ``cannot_links`` (all constraints with provenance) and
    ``prevented_merges`` (fragment merges refused by a cannot-link or flagged by a reliable-size conflict).
    """
    cannot_links = build_cannot_links(nodes, config)
    cannot = CannotLinkIndex(cannot_links)
    prevented: list[dict] = []
    if diagnostics is not None:
        diagnostics["cannot_links"] = cannot_links
        diagnostics["prevented_merges"] = prevented
        diagnostics["cannot_index"] = cannot
    by_frame: dict[int, list[ObservationNode]] = {}
    for node in nodes:
        by_frame.setdefault(node.frame, []).append(node)
    chains: list[PhysicalChain] = []
    for frame in sorted(by_frame):
        groups = _group_same_frame(by_frame[frame], config)
        active = [c for c in chains if 0 < frame - c.last_frame <= config.max_gap_frames]
        cost = np.full((len(active), len(groups)), np.inf)
        for i, chain in enumerate(active):
            for j, group in enumerate(groups):
                values = [pair_cost(chain, node, config) for node in group]
                values = [v for v in values if v is not None]
                if values:
                    cost[i, j] = min(values)
        assigned_groups: set[int] = set()
        if active and groups:
            finite = np.where(np.isfinite(cost), cost, 1e6)
            rows, cols = linear_sum_assignment(finite)
            for i, j in zip(rows, cols):
                if np.isfinite(cost[i, j]):
                    active[i].nodes.extend(groups[j])
                    assigned_groups.add(j)
        for j, group in enumerate(groups):
            if j not in assigned_groups:
                chains.append(PhysicalChain(len(chains), list(group)))
    for chain in chains:
        chain.nodes.sort(key=lambda n: (n.frame, n.camera, n.seamseg_id))
    if config.merge_fragments:
        chains = merge_fragmented_chains(chains, config, cannot, prevented)
    return [c for c in chains if len(c.nodes) >= config.min_chain_nodes]


# ------------------------------------------------------------------------------------- loading
def load_observation_nodes(extraction_dir: str | Path, *, ambiguous_yaw_ratio: float = 0.8) -> list[ObservationNode]:
    """Nodes from ``car_3d_observations.json`` with the 2D track id from ``car_tracklets_2d.json``."""
    extraction_dir = Path(extraction_dir)
    observations = json.loads((extraction_dir / "car_3d_observations.json").read_text())
    tracks = json.loads((extraction_dir / "car_tracklets_2d.json").read_text())
    track_of = {(camera, o["frame"], o["local_id"]): t["track_id"] for camera, track_list in tracks.items() for t in track_list for o in t["observations"]}
    nodes = []
    for o in observations:
        size = np.asarray(o["size"], dtype=float) if o.get("size") is not None else None
        ambiguous = bool(o.get("orientation_ambiguous", False)) or float(o.get("orientation_axis_ratio", 0.0)) >= ambiguous_yaw_ratio
        nodes.append(ObservationNode(
            frame=int(o["frame"]), camera=o["camera"], track_id=int(track_of.get((o["camera"], o["frame"], o["seamseg_id"]), -1)),
            seamseg_id=int(o["seamseg_id"]), center_world0=np.asarray(o["center_world0"], dtype=float),
            cluster_depth=float(o["cluster_depth_median"]), cluster_points=int(o["cluster_points"]), size=size,
            plausible=bool(o["plausible"]), yaw_world0=o.get("yaw_world0"), yaw_reliable=bool(o["plausible"]) and not ambiguous,
            raw={"class": o.get("class"), "score": o.get("score"), "axis_ratio": o.get("orientation_axis_ratio")},
        ))
    nodes.sort(key=lambda n: (n.frame, n.camera, n.seamseg_id))
    return nodes


def chain_confidence(chain: PhysicalChain, config: PhysicalChainConfig, cannot: "CannotLinkIndex | None") -> float:
    """Heuristic 0..1: plausible fraction, temporal coverage, few 2D-track switches, no internal cannot-link violations."""
    frames = chain.frames
    coverage = len(frames) / (frames[-1] - frames[0] + 1)
    plausible = sum(n.plausible for n in chain.nodes) / len(chain.nodes)
    switches = max(0, len(chain.track_ids()) - 1)
    score = 0.4 * coverage + 0.4 * plausible + 0.2 * (1.0 / (1.0 + 0.25 * switches))
    if cannot is not None and cannot.internal_violations(chain):
        score *= 0.5
    return round(float(score), 3)


def chain_report(chains: list[PhysicalChain], extraction_dir: str | Path, config: PhysicalChainConfig, diagnostics: dict | None = None) -> dict:
    """Serializable summary with the mapping to the production segments / candidates / actors."""
    cannot = diagnostics.get("cannot_index") if diagnostics else None
    extraction_dir = Path(extraction_dir)
    segments = json.loads((extraction_dir / "car_3d_segments.json").read_text())
    candidates = json.loads((extraction_dir / "poc_actor_candidates.json").read_text())
    selection_path = extraction_dir / "actor_selection.json"
    actor_of_poc = {}
    if selection_path.is_file():
        actor_of_poc = {s["poc_actor_id"]: s["actor_id"] for s in json.loads(selection_path.read_text())["selected"]}
    segment_of = {(o["frame"], o["camera"], o["seamseg_id"]): s["segment_id"] for s in segments for o in s["observations"]}
    candidate_of_segment = {sid: c for c in candidates for sid in c["component_segments"]}
    report = {"config": config.to_dict(), "chains": []}
    for chain in chains:
        frames = chain.frames
        gaps = [(frames[i], frames[i + 1], frames[i + 1] - frames[i] - 1) for i in range(len(frames) - 1) if frames[i + 1] - frames[i] > 1]
        cands, actors, segs = [], [], []
        for node in chain.nodes:
            sid = segment_of.get(node.key)
            cand = candidate_of_segment.get(sid)
            segs.append(sid)
            cands.append(None if cand is None else cand.get("poc_actor_id", None) if cand.get("poc_actor_id") is not None else f"seg{cand['component_segments']}")
            actors.append(None if cand is None or cand.get("poc_actor_id") is None else actor_of_poc.get(cand["poc_actor_id"]))
        first, last = chain.position(frames[0]), chain.position(frames[-1])
        conflicts_with = sorted({other.chain_id for other in chains if other is not chain and cannot is not None and cannot.conflicts(chain, other)})
        report["chains"].append({
            "chain_id": chain.chain_id, "n_nodes": len(chain.nodes), "frames": [frames[0], frames[-1]], "n_frames": len(frames), "gaps": gaps,
            "motion": motion_regime(chain, config), "reliable_geometry": reliable_geometry(chain, config),
            "cannot_link_chains": conflicts_with, "internal_cannot_link_violations": cannot.internal_violations(chain) if cannot is not None else None,
            "confidence": chain_confidence(chain, config, cannot),
            "cameras": sorted({n.camera for n in chain.nodes}), "track_ids": sorted(chain.track_ids()),
            "segments": sorted({s for s in segs if s is not None}), "candidates": sorted({str(c) for c in cands if c is not None}),
            "actors": sorted({a for a in actors if a is not None}),
            "n_plausible": int(sum(n.plausible for n in chain.nodes)), "displacement_m": float(np.linalg.norm(last - first)),
            "depth_range_m": [float(min(n.cluster_depth for n in chain.nodes)), float(max(n.cluster_depth for n in chain.nodes))],
            "reliable_size": None if chain.reliable_size() is None else [round(float(v), 2) for v in chain.reliable_size()],
            "trajectory": [{"frame": n.frame, "camera": n.camera, "track_id": n.track_id, "seamseg_id": n.seamseg_id, "center_world0": [round(float(v), 3) for v in n.center_world0], "plausible": n.plausible} for n in chain.nodes],
        })
    report["chains"].sort(key=lambda c: -c["n_nodes"])
    if diagnostics:
        report["cannot_links"] = [link.to_dict() for link in diagnostics.get("cannot_links", [])]
        report["prevented_merges"] = diagnostics.get("prevented_merges", [])
        # hypothetical reliable-size veto over the final chains: pairs that are temporally compatible but geometrically conflicting
        vetoes = []
        for i, a in enumerate(chains):
            for b in chains[i + 1:]:
                conflict = geometry_conflict(a, b, config)
                if conflict is not None and (min(b.frames) - max(a.frames) <= config.max_gap_frames and min(a.frames) - max(b.frames) <= config.max_gap_frames):
                    vetoes.append({"chains": [a.chain_id, b.chain_id], **conflict})
        report["geometry_conflicts_between_final_chains"] = vetoes
    return report
