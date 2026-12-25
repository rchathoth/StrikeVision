"""JSON contracts in upright image coordinates, except decoded VideoReport dimensions."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class Method(StrEnum):
    lsd = "lsd"
    hough = "hough"
    both = "both"


class VideoReport(BaseModel):
    schema_version: str = "1.0"
    format: str
    codec: str
    width: int
    height: int
    rotation_ccw: int
    camera: dict[str, str]
    duration_s: float | None
    time_base: str
    nominal_fps: float | None
    effective_fps: float | None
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


class VideoGoalReport(BaseModel):
    schema_version: str = "1.0"
    width: int
    height: int
    status: Literal[
        "candidate", "ambiguous", "not_found", "insufficient_evidence", "unstable"
    ]
    opening: Opening | None = None
    samples: list[GoalSample]
    agreeing_frames: list[int] = []
    max_deviation_px: float | None = None


class BallCandidate(BaseModel):
    box_xyxy: tuple[float, float, float, float]
    confidence: float = Field(ge=0, le=1)
    center: Point
    diameter_px: float | None = Field(gt=0)
    measurement: Literal["circle", "too_small", "clipped", "elongated", "weak_boundary"]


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
