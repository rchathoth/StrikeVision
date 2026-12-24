from pydantic import BaseModel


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
