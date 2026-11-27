"""Stage-by-stage comparison of generated artifacts against surviving historical artifacts.

The comparison is schema-complete: every historical field is compared, list
order included, with field-specific tolerances.  Two deliberate exceptions are
documented as non-contractual:

* ``yaw_base`` / ``yaw_world0`` are compared modulo pi.  The historical values
  carry LAPACK's arbitrary eigenvector sign; the reconstruction canonicalizes
  the box axis (a cuboid is symmetric under a half turn) and restores the
  historical heading only at export time.
* keys that the reconstruction adds (``actor_inventory``,
  ``rejection_reason``, ``training_ready``, ``training_rejection_reason``,
  ``poc_actor_id`` on non-ready candidates was already historical) are
  ignored on the generated side.

Used by the Scene 1 regression test and ``scripts/compare_actor_extraction.py``.
Neither side is ever modified.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

ABS_TOL = 1e-6           # metres, scores, fractions
SCORE_TOL = 1e-6
PIXEL_TOL = 1e-6
ADDED_KEYS = {
    "actor_inventory", "rejection_reason", "training_ready", "training_rejection_reason",
    "orientation_axis_ratio", "orientation_ambiguous",
}
YAW_KEYS = {"yaw_base", "yaw_world0"}
MAX_REPORTED = 200


@dataclass
class StageReport:
    stage: str
    counts: dict
    exact: int = 0
    compared: int = 0
    mismatches: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.mismatches

    def summary(self) -> str:
        status = "OK " if self.ok else "DIFF"
        return f"{status} {self.stage:22s} {self.counts} exact {self.exact}/{self.compared}" + (
            f"; first mismatch: {self.mismatches[0]}" if self.mismatches else ""
        )


def _load(directory: Path, name: str):
    with open(Path(directory) / name, encoding="utf-8") as handle:
        return json.load(handle)


def _yaw_equal(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs((a - b + math.pi / 2) % math.pi - math.pi / 2) < tol


def _diff(generated, reference, path: str, out: list[str], *, tol: float = ABS_TOL) -> None:
    """Recursive schema-complete comparison; appends one message per differing leaf."""
    if len(out) >= MAX_REPORTED:
        return
    if isinstance(reference, dict):
        if not isinstance(generated, dict):
            out.append(f"{path}: expected object")
            return
        for key, ref_value in reference.items():
            if key not in generated:
                out.append(f"{path}.{key}: missing")
                continue
            if key in YAW_KEYS:
                if not _yaw_equal(float(generated[key]), float(ref_value)):
                    out.append(f"{path}.{key}: {generated[key]} vs {ref_value} (mod pi)")
                continue
            _diff(generated[key], ref_value, f"{path}.{key}", out, tol=tol)
        for key in generated:
            if key not in reference and key not in ADDED_KEYS:
                out.append(f"{path}.{key}: unexpected key")
        return
    if isinstance(reference, list):
        if not isinstance(generated, list):
            out.append(f"{path}: expected list")
            return
        if len(generated) != len(reference):
            out.append(f"{path}: length {len(generated)} vs {len(reference)}")
            return
        for index, (gen_item, ref_item) in enumerate(zip(generated, reference)):
            _diff(gen_item, ref_item, f"{path}[{index}]", out, tol=tol)
        return
    if isinstance(reference, bool) or reference is None or isinstance(reference, str):
        if generated != reference:
            out.append(f"{path}: {generated!r} vs {reference!r}")
        return
    if isinstance(reference, (int, float)):
        try:
            if isinstance(generated, bool) or abs(float(generated) - float(reference)) > tol:
                out.append(f"{path}: {generated} vs {reference}")
        except (TypeError, ValueError):
            out.append(f"{path}: {generated!r} vs {reference!r}")
        return
    if generated != reference:
        out.append(f"{path}: {generated!r} vs {reference!r}")


def _compare_records(stage: str, generated: list, reference: list, label) -> StageReport:
    """Element-wise, order-preserving comparison of two record lists."""
    report = StageReport(stage, {"generated": len(generated), "reference": len(reference)})
    report.compared = len(reference)
    if len(generated) != len(reference):
        report.mismatches.append(f"{stage}: {len(generated)} records vs {len(reference)}")
    for index, (gen_item, ref_item) in enumerate(zip(generated, reference)):
        problems: list[str] = []
        _diff(gen_item, ref_item, label(ref_item, index), problems)
        if problems:
            report.mismatches.extend(problems[:5])
        else:
            report.exact += 1
    return report


def compare_tracks_2d(generated: dict, reference: dict) -> StageReport:
    report = StageReport("2D tracks", {
        "tracks": sum(len(v) for v in generated.values()),
        "observations": sum(len(t["observations"]) for v in generated.values() for t in v),
        "reference_tracks": sum(len(v) for v in reference.values()),
    })
    for camera in reference:
        if camera not in generated:
            report.mismatches.append(f"{camera}: missing camera")
            continue
        sub = _compare_records(f"2D tracks {camera}", generated[camera], reference[camera],
                               lambda ref, i: f"{camera} track[{i}] id {ref.get('track_id')}")
        report.compared += sub.compared
        report.exact += sub.exact
        report.mismatches.extend(sub.mismatches)
    for camera in set(generated) - set(reference):
        report.mismatches.append(f"{camera}: unexpected camera")
    return report


def compare_all(generated_dir: str | Path, reference_dir: str | Path) -> list[StageReport]:
    generated_dir, reference_dir = Path(generated_dir), Path(reference_dir)
    reports = [
        compare_tracks_2d(_load(generated_dir, "car_tracklets_2d.json"), _load(reference_dir, "car_tracklets_2d.json")),
        _compare_records("3D observations", _load(generated_dir, "car_3d_observations.json"), _load(reference_dir, "car_3d_observations.json"),
                         lambda ref, i: f"obs[{i}] ({ref['camera']}, {ref['frame']}, {ref['seamseg_id']})"),
        _compare_records("3D tracklets", _load(generated_dir, "car_tracklets_with_3d.json"), _load(reference_dir, "car_tracklets_with_3d.json"),
                         lambda ref, i: f"tracklet[{i}] ({ref['camera']}, track {ref['track_id']})"),
        _compare_records("segments", _load(generated_dir, "car_3d_segments.json"), _load(reference_dir, "car_3d_segments.json"),
                         lambda ref, i: f"segment[{i}] id {ref['segment_id']}"),
    ]
    gen_links, ref_links = _load(generated_dir, "car_segment_link_candidates.json"), _load(reference_dir, "car_segment_link_candidates.json")
    links = StageReport("segment links", {
        "candidates": len(gen_links["all_candidates"]), "mutual": len(gen_links["mutual_best"]),
        "reference_candidates": len(ref_links["all_candidates"]), "reference_mutual": len(ref_links["mutual_best"]),
    })
    for key in ("all_candidates", "mutual_best"):
        sub = _compare_records(f"links {key}", gen_links[key], ref_links[key], lambda ref, i, key=key: f"{key}[{i}] ({ref['A']}->{ref['B']})")
        links.compared += sub.compared
        links.exact += sub.exact
        links.mismatches.extend(sub.mismatches)
    reports.append(links)
    gen_c, ref_c = _load(generated_dir, "poc_actor_candidates.json"), _load(reference_dir, "poc_actor_candidates.json")
    candidates = _compare_records("candidates", gen_c, ref_c, lambda ref, i: f"candidate[{i}] segments {ref['component_segments']}")
    candidates.counts["ready"] = sum(c["ready_for_poc"] for c in gen_c)
    candidates.counts["reference_ready"] = sum(c["ready_for_poc"] for c in ref_c)
    candidates.counts["inventory"] = sum(bool(c.get("actor_inventory")) for c in gen_c)
    reports.append(candidates)
    return reports
