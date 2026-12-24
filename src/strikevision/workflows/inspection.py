from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import av

from ..ingestion.video import frames, video_stream
from ..schemas.video import VideoReport
from ..visualization.debug import debug_writer


def inspect_video(
    path: Path, *, slow_motion=False, debug: Path | None = None
) -> VideoReport:
    if not path.is_file():
        raise ValueError(f"Expected a local video file: {path}")
    with av.open(str(path)) as source:
        stream = video_stream(source)
        rate = stream.base_rate or stream.average_rate
        tags = source.metadata | stream.metadata
        camera = {
            k: v
            for k, v in tags.items()
            if any(
                key in k.lower() for key in ("camera", "make", "model", "lens", "focal")
            )
        }
        issues = Counter()
        count = 0
        with (
            debug_writer(debug, stream.average_rate or rate)
            if debug
            else nullcontext() as write
        ):
            for frame in frames(source, stream):
                if count == 0:
                    first = frame.timestamp
                    height, width = frame.rgb.shape[:2]
                    rotation = frame.rotation_ccw
                elif (
                    frame.rgb.shape[:2] != (height, width)
                    or rotation != frame.rotation_ccw
                ):
                    raise ValueError(
                        "Frame dimensions or orientation changed during recording"
                    )
                issues.update(frame.flags)
                count += 1
                if write:
                    write(frame)
            if not count:
                raise ValueError("No decodable video frames")
        valid = count > 1 and not (
            issues["missing_timestamp"] or issues["non_increasing_timestamp"]
        )
        fps = float((count - 1) / (frame.timestamp - first)) if valid else None
        status = (
            "unknown_capture_rate"
            if slow_motion
            else "assumed_normal_speed"
            if valid
            else "invalid_timestamps"
        )
        capture = fps if not slow_motion else None
        return VideoReport(
            format=source.format.name,
            codec=stream.codec_context.name,
            width=width,
            height=height,
            rotation_ccw=rotation,
            camera=camera,
            duration_s=float(stream.duration * stream.time_base)
            if stream.duration is not None
            else None,
            time_base=str(stream.time_base),
            nominal_fps=float(rate) if rate else None,
            effective_fps=fps,
            frame_count=count,
            issues=dict(issues),
            timing_status=status,
            minimum_fps_met=capture >= 30 if capture is not None else None,
            advanced_fps_met=capture >= 60 if capture is not None else None,
        )
