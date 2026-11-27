"""Configuration for the reconstructed KITScenes dynamic-actor extraction.

Every threshold is exposed here.  ``docs/reconstruction.md``
records which values were recovered exactly from the surviving Scene 1
artifacts and which are inferred (consistent with the artifacts but not
uniquely determined by them).  ``VERSION`` must change whenever the algorithm
or any default changes, because it is recorded in preparation manifests and
invalidates cached preparations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

VERSION = "1.5.0"  # 1.5.0: optional box completion, world-frame 3D tracking and multi-class vehicles (legacy defaults unchanged); 1.4.0: six-camera SegFormer vehicle-cluster removal evidence

CAR_CLASS_ID = 58  # SeamSeg (Mapillary Vistas) "car" class used by the historical pipeline.

# Cameras carrying SeamSeg instance predictions in KITScenes (front and rear ring cameras).
DEFAULT_CAMERAS: tuple[str, ...] = ("camera_ring_front", "camera_ring_rear")

# SeamSeg (Mapillary Vistas 65) rigid road-vehicle categories (``metadata.bin`` of seamseg_r50_vistas).
VEHICLE_CLASS_NAMES: dict[int, str] = {57: "bus", 58: "car", 59: "caravan", 61: "other_vehicle", 62: "trailer", 63: "truck"}
ROAD_VEHICLE_CLASSES: tuple[int, ...] = (57, 58, 59, 61, 62, 63)


def class_name(class_id: int) -> str:
    return VEHICLE_CLASS_NAMES.get(int(class_id), "car")


@dataclass(frozen=True)
class Tracking2DConfig:
    """Per-camera Hungarian tracking of SeamSeg car instances (exact on Scene 1)."""

    max_frame_gap: int = 2            # a track stays matchable for up to 2 frames without a detection
    gate_center_distance: float = 1.25  # |Δcenter| / max(diag_track, diag_detection) must be <= this
    distance_weight: float = 0.25      # cost = (1 - IoU) + distance_weight * normalized center distance


@dataclass(frozen=True)
class LidarAssociationConfig:
    """Top-LiDAR points projected into the camera and tested against the instance mask (exact)."""

    min_depth: float = 0.1            # camera-frame depth must exceed this before projection
    min_cluster_points: int = 15      # observations whose selected cluster is smaller are dropped (exact bound: 13 dropped, 15 kept)


@dataclass(frozen=True)
class ClusterConfig:
    """One-dimensional DBSCAN on camera depth, largest cluster (897 / 897 historical Scene 1 observations reproduced)."""

    method: str = "dbscan_depth"
    eps: float = 0.4                  # neighbourhood radius in metres of depth
    min_samples: int = 10             # core point threshold (neighbourhood count including the point itself)


@dataclass(frozen=True)
class Box3DConfig:
    """PCA box estimator (exact): yaw from the principal xy axis, percentile extents."""

    percentile_low: float = 2.0
    percentile_high: float = 98.0
    plausible_length: tuple[float, float] = (2.5, 7.0)
    plausible_width: tuple[float, float] = (1.2, 3.0)
    plausible_height: tuple[float, float] = (0.8, 1.75)
    ambiguous_axis_ratio: float = 0.8   # diagnostic only: heading flagged when lambda_min/lambda_max >= this


@dataclass(frozen=True)
class CompletionConfig:
    """Box completion: an observation whose LiDAR cluster shows a single face of the vehicle (PCA box implausible)
    is completed to a size target anchored on the visible face and extended away from the ego along the heading.

    Heading: the 2D track's own motion in world0 (local centred difference when the vehicle moves at least
    ``local_step_for_heading`` m/frame, else the net direction when the track moved ``min_track_displacement_for_heading``),
    else the PCA axis (side face when the visible length >= ``pca_side_face_min_length``, end face when <= ``pca_end_face_max_length``).
    Size target: the track's median plausible size when it has ``min_plausible_for_track_target`` plausible observations, else
    ``targets[class]`` (effective sizes of the legacy estimator on well-observed vehicles; car = median validated actor).
    Disabled by default (legacy behaviour byte-exact)."""

    enabled: bool = False
    min_track_displacement_for_heading: float = 2.0
    local_step_for_heading: float = 0.3
    heading_window: int = 3
    min_plausible_for_track_target: int = 2
    pca_side_face_min_length: float = 3.5
    pca_end_face_max_length: float = 2.5
    completion_margin: float = 0.3      # a visible extent within this margin of the target is left as measured
    targets: dict = field(default_factory=lambda: {
        "car": (3.4, 1.5, 1.3), "bus": (11.0, 2.5, 3.0), "truck": (7.0, 2.4, 2.8),
        "caravan": (5.0, 2.0, 2.2), "trailer": (5.0, 2.0, 2.2), "other_vehicle": (5.0, 2.0, 2.0),
    })
    # plausibility ranges per class for the non-car categories (car keeps Box3DConfig)
    plausible: dict = field(default_factory=lambda: {
        "bus": ((5.0, 20.0), (1.5, 3.5), (1.5, 4.5)), "truck": ((3.0, 20.0), (1.5, 3.5), (1.2, 4.5)),
        "caravan": ((2.5, 12.0), (1.2, 3.5), (1.0, 4.0)), "trailer": ((1.5, 20.0), (1.0, 3.5), (0.5, 4.5)),
        "other_vehicle": ((2.0, 20.0), (1.0, 3.5), (0.8, 4.5)),
    })


@dataclass(frozen=True)
class Tracking3DConfig:
    """World-frame tracking. ``mode="legacy"``: per-camera segments + same-camera mutual-best linking (exact).
    ``mode="world_cv"``: constant-velocity tracker in world0 over the observations of every camera; one primary observation per
    frame (largest cluster), other cameras' observations of the same object become ``secondary_observations``."""

    mode: str = "legacy"
    gate_base_m: float = 2.0
    gate_per_frame_m: float = 0.5
    max_gap: int = 15
    velocity_window: int = 5
    same_track_bonus: float = 0.5       # cost multiplier when the observation continues the track's last 2D tracklet
    secondary_merge_m: float = 2.5      # a second camera's observation within this distance of the frame's primary is merged
    # The per-frame gate growth is scaled by min(1, speed / gate_speed_ref): a stationary track (parked car) keeps the base gate
    # over any gap, so it cannot hop to the next parked car along the street; a moving track keeps the full growth.
    gate_speed_ref: float = 1.0         # m/frame at which the full per-frame gate growth applies
    gate_unknown_speed_m: float = 4.0   # base gate while a track has a single observation (speed unknown): fast traffic (3 m/frame on
                                        # arterials) must reach its second observation; parked-car chains that slip through are
                                        # demoted by the LiDAR motion filter
    max_step_per_frame: float = 3.0     # safety split of a finished track at larger world0 steps (legacy segment-split constant)


@dataclass(frozen=True)
class MotionFilterConfig:
    """LiDAR motion filter (see motion_filter.py): demote training-ready candidates whose measured clusters coincide with the
    scans ``baseline`` frames away (parked vehicles, chains of parked vehicles). Disabled by default."""

    enabled: bool = False
    baseline: int = 5                 # frames between the observation and the comparison scans (both sides, max)
    radius: float = 0.3               # metres: a cluster point is static when a scan point lies within this distance
    static_min_overlap: float = 0.6   # an observation is static when >= this fraction of its points are static
    min_moving_observations: int = 4  # a training candidate needs at least this many LiDAR-moving observations (a stop-and-go
                                      # vehicle keeps its moving phase; a parked vehicle or a chain of parked vehicles has none)


@dataclass(frozen=True)
class EgoMaskConfig:
    """Ego-hull guard (see ego_guard.py): a SeamSeg detection whose instance mask lies mostly inside the canonical KITScenes
    ego mask of its camera (the dataset asset the trainer uses to exclude ego pixels; roof dome in the rear camera) is the ego's
    own hull, not a vehicle: its LiDAR cluster is the road behind the ego and moves with the ego (a fixed ego-frame position,
    world displacement = ego path), so it passes every motion test. Dropped before 2D tracking; cameras without a canonical
    mask (camera_ring_front) are not filtered. Disabled by default (exactness of the validated outputs)."""

    enabled: bool = False
    max_coverage: float = 0.5   # drop when >= this fraction of the instance-mask pixels lie inside the ego mask


@dataclass(frozen=True)
class SegmentConfig:
    max_step_per_frame: float = 3.0   # world0 displacement per frame above which a tracklet is split


@dataclass(frozen=True)
class LinkConfig:
    velocity_window: int = 7          # observations used for the per-axis median step velocity (exact)
    forward_weight: float = 0.5       # score = 0.5*forward + 0.5*backward + 0.75*|Δv| + 0.02*gap (exact)
    backward_weight: float = 0.5
    velocity_weight: float = 0.75
    gap_weight: float = 0.02
    min_observations: int = 3         # both segments need at least this many 3D observations (exact bound)
    max_gap: int = 15                 # frames between segments (exact bound: 15 accepted, 17 rejected)
    max_candidate_score: float = 2.0  # inferred: candidates 0.06..1.69 included, 2.20 excluded
    accept_score: float = 0.6         # inferred: mutual links <=0.574 merged, >=0.741 rejected


@dataclass(frozen=True)
class CandidateConfig:
    min_observations: int = 7         # ready_for_poc (exact)
    min_displacement: float = 1.0     # ready_for_poc (exact)


@dataclass(frozen=True)
class InventoryConfig:
    """Actor inventory used for dynamic/static separation (INFERRED POLICY, no historical artifact).

    A candidate is a real vehicle for static removal when it has car-sized
    boxes on at least ``min_plausible_observations`` observations and at least
    ``min_observations`` observations in total.  Internal gaps of up to
    ``max_interpolation_gap`` frames are filled with interpolated boxes for
    static removal only.
    """

    min_plausible_observations: int = 2
    min_observations: int = 3
    interpolate_gaps: bool = True
    max_interpolation_gap: int = 10


@dataclass(frozen=True)
class SemanticRemovalConfig:
    """Six-camera SegFormer vehicle clusters (removal-only evidence, validated offline as policy "B1").

    Cityscapes trainIds 13 car, 14 truck, 15 bus: rigid road vehicles only
    (person/rider/motorcycle/bicycle deliberately excluded in this phase).
    Connected components of the vehicle mask act as pseudo-instances; the
    existing depth DBSCAN (``ClusterConfig``) runs per component and only the
    nearest cluster (the visible surface) is kept.
    """

    vehicle_classes: tuple[int, ...] = (13, 14, 15)
    connectivity: int = 8
    nearest_cluster_only: bool = True


@dataclass(frozen=True)
class StaticRemovalConfig:
    """Evidence layers cut out of the static/ground LiDAR clouds (union).

    ``measured_clusters``: the exact LiDAR points of every accepted
    SeamSeg-associated depth cluster (``measured_clusters.*``), regardless of
    the plausibility of the PCA box fitted to them and of the candidate's
    inventory decision.  ``segformer_vehicle_clusters``: the six-camera
    SegFormer vehicle clusters (``removal_evidence/segformer_vehicle_clusters.*``),
    which cover vehicles outside the two SeamSeg cameras.  The inventory boxes
    and the bounded interpolated boxes are always applied.
    """

    measured_clusters: bool = True
    segformer_vehicle_clusters: bool = True
    semantic: SemanticRemovalConfig = field(default_factory=SemanticRemovalConfig)


@dataclass(frozen=True)
class SelectionConfig:
    """Training-ready selection: INFERRED POLICY that reproduces the five validated Scene 1 actors."""

    require_ready: bool = True
    min_displacement: float = 5.0
    class_name: str = "car"
    # "historical": box +x points against the net direction of travel (reproduces the validated
    # Scene 1 export, where LAPACK's eigenvector sign happened to be consistent along each track);
    # "forward": box +x points along the direction of travel.
    heading: str = "historical"


@dataclass(frozen=True)
class ActorExtractionConfig:
    cameras: tuple[str, ...] = DEFAULT_CAMERAS
    car_class_id: int = CAR_CLASS_ID
    # SeamSeg source policy (never mixed within a clip):
    #   "existing" (default): dataset-supplied processed/seamseg_instances only; the canonical, Scene 1-exact path.
    #   "generate": EXPERIMENTAL in-repository producer (ported upstream inference + reconstructed exporter,
    #               approximates the historical predictions); must be selected explicitly.
    #   "auto": convenience mode, dataset-supplied when complete, otherwise the experimental producer; explicit only.
    seamseg_source: str = "existing"
    # SeamSeg categories kept as actor detections (legacy: car only). See VEHICLE_CLASS_NAMES / ROAD_VEHICLE_CLASSES.
    vehicle_classes: tuple[int, ...] = (CAR_CLASS_ID,)
    # The extraction never reads pixels; with True a selection whose raw camera images were deleted (retained SeamSeg + LiDAR
    # + poses + calibration) is accepted and the fact is recorded in seamseg_source.json.
    allow_missing_images: bool = False
    tracking: Tracking2DConfig = field(default_factory=Tracking2DConfig)
    ego_mask: EgoMaskConfig = field(default_factory=EgoMaskConfig)
    association: LidarAssociationConfig = field(default_factory=LidarAssociationConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    box: Box3DConfig = field(default_factory=Box3DConfig)
    completion: CompletionConfig = field(default_factory=CompletionConfig)
    tracking3d: Tracking3DConfig = field(default_factory=Tracking3DConfig)
    motion_filter: MotionFilterConfig = field(default_factory=MotionFilterConfig)
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    link: LinkConfig = field(default_factory=LinkConfig)
    candidate: CandidateConfig = field(default_factory=CandidateConfig)
    inventory: InventoryConfig = field(default_factory=InventoryConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    static_removal: StaticRemovalConfig = field(default_factory=StaticRemovalConfig)

    def to_dict(self) -> dict:
        return {"version": VERSION, **asdict(self)}

    @classmethod
    def from_overrides(cls, overrides: dict | None) -> "ActorExtractionConfig":
        """Config with nested overrides applied, e.g. ``{"completion": {"enabled": true}, "tracking3d": {"mode": "world_cv"}}``.

        Unknown keys raise ``KeyError``; nested dataclasses are replaced field-wise; tuples stay tuples."""
        config = cls()
        if not overrides:
            return config
        return _apply_overrides(config, overrides)


def _apply_overrides(obj, overrides: dict):
    from dataclasses import fields, is_dataclass, replace
    names = {f.name: f for f in fields(obj)}
    updates = {}
    for key, value in overrides.items():
        if key not in names:
            raise KeyError(f"unknown actor-extraction config field {key!r} on {type(obj).__name__}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            updates[key] = _apply_overrides(current, value)
        elif isinstance(current, tuple) and isinstance(value, (list, tuple)):
            updates[key] = tuple(value)
        else:
            updates[key] = value
    return replace(obj, **updates)
