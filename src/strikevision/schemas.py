"""JSON contracts in upright image coordinates, except decoded VideoReport dimensions."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class Method(StrEnum):
    lsd = "lsd"
    hough = "hough"
    both = "both"


MatrixRow = tuple[float, float, float]


class EstimatedIntrinsics(BaseModel):
    status: Literal["estimated"] = "estimated"
    method: Literal["35mm_equivalent_diagonal", "joint", "goal_geometry"] = (
        "35mm_equivalent_diagonal"
    )
    width: int
    height: int
    matrix: tuple[MatrixRow, MatrixRow, MatrixRow]


class UnavailableIntrinsics(BaseModel):
    status: Literal["unavailable"] = "unavailable"
    reason: Literal[
        "missing_35mm_equivalent",
        "invalid_focal_length",
        "unsupported_rotation",
        "invalid_pixel_aspect_ratio",
    ]
    matrix: None = None


class VideoReport(BaseModel):
    schema_version: str = "1.2"
    format: str
    codec: str
    width: int
    height: int
    rotation_ccw: int
    camera: dict[str, str]
    physical_focal_length_mm: float | None = Field(
        default=None, gt=0, allow_inf_nan=False
    )
    focal_length_35mm_equivalent_mm: float | None = Field(
        default=None, gt=0, allow_inf_nan=False
    )
    intrinsics: EstimatedIntrinsics | UnavailableIntrinsics | None = None
    duration_s: float | None
    time_base: str
    nominal_fps: float | None
    effective_fps: float | None
    effective_capture_fps: float | None = None
    capture_time_scale: float | None = None
    frame_count: int
    issues: dict[str, int]
    timing_status: str
    minimum_fps_met: bool | None
    advanced_fps_met: bool | None


Point = tuple[float, float]


class Opening(BaseModel):
    top_left: Point
    top_right: Point
    bottom_right: Point
    bottom_left: Point

    @classmethod
    def from_polygon(cls, points):
        tl, tr, br, bl = points
        return cls(top_left=tl, top_right=tr, bottom_right=br, bottom_left=bl)

    def polygon(self):
        return [self.top_left, self.top_right, self.bottom_right, self.bottom_left]


class GoalReport(BaseModel):
    schema_version: str = "1.0"
    width: int
    height: int
    status: Literal["candidate", "ambiguous", "not_found"]
    opening: Opening | None = None
    candidate_count: int


class GoalSample(BaseModel):
    frame_index: int
    detection: GoalReport | None  # A corrupt sample has no detection.


GoalConsensusStatus = Literal[
    "candidate", "ambiguous", "not_found", "insufficient_evidence", "unstable"
]


class VideoGoalReport(BaseModel):
    schema_version: str = "1.0"
    width: int
    height: int
    status: GoalConsensusStatus
    opening: Opening | None = None
    samples: list[GoalSample]
    agreeing_frames: list[int] = []
    max_deviation_px: float | None = None


class CameraPose(BaseModel):
    position_m: MatrixRow
    forward: MatrixRow
    rotation_cv: tuple[MatrixRow, MatrixRow, MatrixRow]
    translation_cv_m: MatrixRow
    reprojection_rmse_px: float


class PoseEstimate(BaseModel):
    status: Literal["estimated", "ambiguous", "unavailable"]
    reason: (
        Literal[
            "missing_intrinsics",
            "missing_opening",
            "invalid_opening",
            "invalid_intrinsics",
            "solver_failed",
            "no_physical_solution",
            "high_reprojection_error",
            "competing_poses",
        ]
        | None
    ) = None
    pose: CameraPose | None = None
    alternatives: list[CameraPose] = Field(default_factory=list)


class CalibrationReport(BaseModel):
    schema_version: str = "1.2"
    samples: list[GoalSample] = Field(default_factory=list, exclude=True)
    image_width: int | None = Field(default=None, gt=0)
    image_height: int | None = Field(default=None, gt=0)
    pixel_aspect_ratio: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    goal_width_m: float = Field(gt=0, allow_inf_nan=False)
    goal_height_m: float = Field(gt=0, allow_inf_nan=False)
    goal_status: GoalConsensusStatus
    opening: Opening | None
    intrinsics: EstimatedIntrinsics | UnavailableIntrinsics
    solution: PoseEstimate
    corner_jitter_px: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @property
    def image_size(self) -> tuple[int, int] | None:
        if self.intrinsics.status == "estimated":
            return self.intrinsics.width, self.intrinsics.height
        if self.image_width and self.image_height:
            return self.image_width, self.image_height
        return None


class DistanceEstimate(BaseModel):
    status: Literal["estimated", "unavailable"]
    reason: (
        Literal[
            "ambiguous_pose",
            "missing_pose",
            "missing_intrinsics",
            "no_stationary_ball",
            "invalid_center",
            "invalid_geometry",
            "near_horizon",
            "behind_camera",
            "outside_field",
            "joint_fit_failed",
            "high_uncertainty",
        ]
        | None
    ) = None
    origin_m: MatrixRow | None = None
    distance_m: float | None = None
    pixel_sensitivity_m: float | None = None
    distance_std_m: float | None = None
    # In-memory joint camera and X,Z covariance for trajectory propagation.
    calibration_covariance: list[list[float]] | None = Field(default=None, exclude=True)
    diameter_sensitivity: list[float] | None = Field(default=None, exclude=True)


class StationaryBall(BaseModel):
    first_frame: int
    last_frame: int
    center: Point
    diameter_px: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    circle_count: int = Field(default=0, ge=0)
    ellipse_count: int = Field(default=0, ge=0)
    # For a pooled constraint only. Gaps between these windows are not rests.
    source_windows: list[tuple[int, int]] = Field(default_factory=list)


class JointCalibration(BaseModel):
    status: Literal["estimated", "unavailable", "ambiguous"]
    reason: (
        Literal[
            "missing_calibration",
            "no_stationary_ball",
            "no_reliable_diameter",
            "invalid_observation",
            "inconsistent_geometry",
            "competing_poses",
            "ill_conditioned",
        ]
        | None
    ) = None
    observations: list[StationaryBall] = Field(default_factory=list)
    rejected_observations: list[int] = Field(default_factory=list)
    shots: list[DistanceEstimate] = Field(default_factory=list)
    pose: CameraPose | None = None
    intrinsics: EstimatedIntrinsics | None = None
    radial_k1: float | None = None
    radial_k1_std: float | None = None
    focal_scale_std: float | None = None
    camera_position_std_m: MatrixRow | None = None
    diameter_residuals_px: list[float | None] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0, le=1)


class DistanceReport(BaseModel):
    schema_version: str = "1.1"
    calibration: CalibrationReport
    ball_diameter_m: float
    stationary_ball: StationaryBall | None
    shot: DistanceEstimate
    joint: JointCalibration | None = None


class BallCandidate(BaseModel):
    box_xyxy: tuple[float, float, float, float]
    confidence: float = Field(ge=0, le=1)
    center: Point
    diameter_px: float | None = Field(gt=0)
    measurement: Literal[
        "ellipse", "circle", "too_small", "clipped", "elongated", "weak_boundary"
    ]


class BallFrame(BaseModel):
    frame_index: int
    timestamp_s: float | None
    flags: list[str]
    width: int
    height: int
    candidates: list[BallCandidate]


class TrackPoint(BaseModel):
    source: Literal[
        "full", "crop", "foreground", "predicted", "bidirectional", "missing"
    ]
    forward_center: Point | None = None
    center: Point | None = None
    observation: BallCandidate | None = None
    transverse_width_px: float | None = Field(default=None, gt=0)


class TrackedFrame(BaseModel):
    frame_index: int
    timestamp_s: float | None
    width: int
    height: int
    flags: list[str]
    track_id: int | None
    point: TrackPoint
    crop_attempted: bool


class ShotEvent(BaseModel):
    """A candidate kick and its measured image-space trajectory."""

    shot_id: int
    track_id: int
    setup: StationaryBall | None
    origin_px: Point
    last_rest_frame: int
    last_rest_s: float
    contact_s: float
    first_motion_frame: int
    first_motion_s: float
    confirmed_frame: int
    observations: list[TrackedFrame]
    last_observed_frame: int
    last_observed_s: float
    end_reason: Literal[
        "track_lost", "stationary", "discontinuity", "end_of_stream", "time_limit"
    ]
    review_end_frame: int


class ShotReport(BaseModel):
    schema_version: str = "1.0"
    capture_time_scale: float | None = None
    frame_issues: dict[str, int] = Field(default_factory=dict)
    frame_count: int
    shots: list[ShotEvent]


class ShotMetrics(BaseModel):
    """Estimated quantities use SI units except spin rate. Missing values are excluded."""

    shot_id: int
    origin_m: MatrixRow | None = None
    distance_m: float | None = None
    average_speed_mps: float | None = None
    speed_interval_s: Point | None = None
    peak_speed_mps: float | None = None
    placement_m: Point | None = None
    placement_uncertainty_m: Point | None = None
    flight_time_s: float | None = None
    flight_time_uncertainty_s: float | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    curvature_m: float | None = None
    spin_rpm: float | None = None
    spin_axis: MatrixRow | None = None
    foot: Literal["left", "right", "unknown"] = "unknown"
    outcome: Literal["goal", "miss", "unknown"] = "unknown"
    frame_contact: Literal["possible", "unknown"] = "unknown"
    reasons: dict[str, str] = Field(default_factory=dict)
