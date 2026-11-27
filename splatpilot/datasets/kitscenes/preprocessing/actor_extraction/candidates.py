"""Actor candidates (exact): one per connected component of segments.

Observations of all member segments are merged in frame order.
``stable_size`` is the per-axis median of the sizes of plausible observations
(``None`` when none is plausible).  ``ready_for_poc`` holds when a stable size
exists, ``n_obs >= 7`` and ``displacement_m >= 1.0``.  Candidates are ordered
ready-first by descending observation count (stable over ascending smallest
segment id), and ``poc_actor_id`` numbers the ready candidates in that order.
"""

from __future__ import annotations

import numpy as np

from .config import CandidateConfig
from .segments import trajectory_metrics


def build_candidates(segments: list[dict], components: list[list[int]], config: CandidateConfig) -> list[dict]:
    by_id = {s["segment_id"]: s for s in segments}
    candidates = []
    for component in components:
        members = [by_id[sid] for sid in component]
        observations = sorted(
            (o for s in members for o in s["observations"]),
            key=lambda o: (o["frame"], o["camera"], o["seamseg_id"]),
        )
        secondary = sorted((o for s in members for o in s.get("secondary_observations", [])), key=lambda o: (o["frame"], o["camera"], o["seamseg_id"]))
        plausible = [o["size"] for o in observations if o["plausible"]]
        stable = np.median(np.array(plausible, dtype=np.float64), axis=0).tolist() if plausible else None
        metrics = trajectory_metrics(observations)
        ready = stable is not None and len(observations) >= config.min_observations and metrics["displacement_m"] >= config.min_displacement
        candidates.append({
            "component_segments": list(component),
            "camera": sorted({s["camera"] for s in members}),
            "first_frame": observations[0]["frame"],
            "last_frame": observations[-1]["frame"],
            "n_obs": len(observations),
            "n_plausible": len(plausible),
            **metrics,
            "stable_size": stable,
            "ready_for_poc": bool(ready),
            "observations": observations,
            **({"secondary_observations": secondary, "n_completed": int(sum(bool(o.get("completed")) for o in observations))} if secondary or any(o.get("completed") for o in observations) else {}),
        })
    # Historical order: components by smallest segment id, then a stable sort placing
    # ready candidates first and sorting each group by descending observation count.
    candidates.sort(key=lambda c: min(c["component_segments"]))
    candidates.sort(key=lambda c: (not c["ready_for_poc"], -c["n_obs"]))
    next_id = 0
    for candidate in candidates:
        if candidate["ready_for_poc"]:
            candidate["poc_actor_id"] = next_id
            next_id += 1
        else:
            candidate["poc_actor_id"] = None
    return candidates
