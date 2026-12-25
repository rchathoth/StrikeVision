from typing import Literal

from pydantic import BaseModel

Point = tuple[float, float]


class Opening(BaseModel):
    top_left: Point
    top_right: Point
    bottom_right: Point
    bottom_left: Point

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
