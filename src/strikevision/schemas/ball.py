"""Ball candidates in upright source pixels."""

from typing import Literal

from pydantic import BaseModel, Field


class BallCandidate(BaseModel):
    box_xyxy: tuple[float, float, float, float]
    confidence: float = Field(ge=0, le=1)
    center: tuple[float, float]
    diameter_px: float | None = Field(gt=0)
    measurement: Literal["circle", "too_small", "clipped", "elongated", "weak_boundary"]


class BallFrame(BaseModel):
    frame_index: int
    timestamp_s: float | None
    flags: list[str]
    width: int
    height: int
    candidates: list[BallCandidate]
