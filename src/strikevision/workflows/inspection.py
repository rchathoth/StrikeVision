import math
from collections import Counter
from pathlib import Path

from ..calibration.intrinsics import estimate_intrinsics
from ..ingestion.camera import read_camera_metadata
from ..ingestion.video import frames, open_video
from ..schemas import VideoReport
from ..visualization import debug_writer
from .shots import validate_time_scale


def inspect_video(
    path: Path,
    *,
    slow_motion=False,
    capture_time_scale: float | None = None,
    debug: Path | None = None,
) -> VideoReport:
    scale = validate_time_scale(capture_time_scale, slow_motion=slow_motion)
    with open_video(path, local=True) as (source, stream):
        rate = stream.base_rate or stream.average_rate
        camera = read_camera_metadata(path, source, stream)
        issues = Counter()
        with debug_writer(debug, stream.average_rate or rate) as write:
            for frame in frames(source, stream, issues=issues):
                if frame.index == 0:
                    first = frame.timestamp
                issues.update(frame.flags)
                if write:
                    write(frame)
        count = frame.index + 1
        height, width = frame.rgb.shape[:2]
        valid = count > 1 and not (
            issues["missing_timestamp"] or issues["non_increasing_timestamp"]
        )
        fps = float((count - 1) / (frame.timestamp - first)) if valid else None
        status = "assumed_normal_speed" if valid else "invalid_timestamps"
        if valid and capture_time_scale is not None:
            status = "supplied_capture_scale"
        capture = None if slow_motion or fps is None else fps / scale
        if capture is not None and not 0 < capture < math.inf:
            raise ValueError("Invalid effective capture rate")
        return VideoReport(
            format=source.format.name,
            codec=stream.codec_context.name,
            width=width,
            height=height,
            rotation_ccw=frame.rotation_ccw,
            camera=camera.tags,
            physical_focal_length_mm=camera.physical_focal_length_mm,
            focal_length_35mm_equivalent_mm=camera.focal_length_35mm_equivalent_mm,
            intrinsics=estimate_intrinsics(
                width,
                height,
                focal_length_35mm_equivalent_mm=camera.focal_length_35mm_equivalent_mm,
                rotation_ccw=frame.rotation_ccw,
                sample_aspect_ratio=stream.sample_aspect_ratio,
            ),
            duration_s=float(stream.duration * stream.time_base)
            if stream.duration is not None
            else None,
            time_base=str(stream.time_base),
            nominal_fps=float(rate) if rate else None,
            effective_fps=fps,
            capture_time_scale=capture_time_scale,
            effective_capture_fps=capture,
            frame_count=count,
            issues=dict(issues),
            timing_status="unknown_capture_rate" if slow_motion else status,
            minimum_fps_met=capture >= 30 if capture is not None else None,
            advanced_fps_met=capture >= 60 if capture is not None else None,
        )
