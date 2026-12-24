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
