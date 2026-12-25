from collections import Counter
from pathlib import Path

from ..ingestion.video import frames, open_video
from ..schemas import VideoReport
from ..visualization import debug_writer


def inspect_video(
    path: Path, *, slow_motion=False, debug: Path | None = None
) -> VideoReport:
    with open_video(path, local=True) as (source, stream):
        rate = stream.base_rate or stream.average_rate
        tags = source.metadata | stream.metadata
        keys = ("camera", "make", "model", "lens", "focal")
        camera = {
            k: v for k, v in tags.items() if any(key in k.lower() for key in keys)
        }
        issues = Counter()
        with debug_writer(debug, stream.average_rate or rate) as write:
            for frame in frames(source, stream, fixed=True):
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
        capture = None if slow_motion else fps
        return VideoReport(
            format=source.format.name,
            codec=stream.codec_context.name,
            width=width,
            height=height,
            rotation_ccw=frame.rotation_ccw,
            camera=camera,
            duration_s=float(stream.duration * stream.time_base)
            if stream.duration is not None
            else None,
            time_base=str(stream.time_base),
            nominal_fps=float(rate) if rate else None,
            effective_fps=fps,
            frame_count=count,
            issues=dict(issues),
            timing_status="unknown_capture_rate" if slow_motion else status,
            minimum_fps_met=capture >= 30 if capture is not None else None,
            advanced_fps_met=capture >= 60 if capture is not None else None,
        )
