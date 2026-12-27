"""Segment shots from video or a saved ball track."""

import math
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from pydantic import ValidationError

from ..schemas import TrackedFrame
from ..segmentation import segment_shots


def _read_track(path: Path) -> Iterator[TrackedFrame]:
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            try:
                yield TrackedFrame.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(f"{path}, line {number}: {exc}") from exc


def validate_time_scale(value: float | None, *, slow_motion=False) -> float:
    if value is None:
        return 1.0
    if slow_motion:
        raise ValueError("Use either --slow-motion or a known capture time scale")
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Expected a positive finite capture time scale")
    return value


def segment_recording(rows, capture_time_scale=None):
    """Keep source rows replayable. Scale elapsed times before contact detection."""
    factor = validate_time_scale(capture_time_scale)
    issues = Counter()

    def timed_rows():
        previous = None
        for row in rows:
            t = row.timestamp_s
            flags = set(row.flags)
            if t is None or not math.isfinite(t * factor):
                flags.add("missing_timestamp")
            elif (
                previous is not None
                and previous.timestamp_s is not None
                and t <= previous.timestamp_s
            ):
                flags.add("non_increasing_timestamp")
            if previous is not None:
                if row.frame_index != previous.frame_index + 1:
                    issues["discontinuous_index"] += 1
                if (row.width, row.height) != (previous.width, previous.height):
                    flags.add("geometry_change")
            issues.update(sorted(flags))
            previous = row
            if factor != 1 or flags.difference(row.flags):
                row = row.model_copy(
                    update={
                        "timestamp_s": t * factor if t is not None else None,
                        "flags": sorted(flags),
                    }
                )
            yield row

    report = segment_shots(timed_rows())
    report.capture_time_scale = capture_time_scale
    report.frame_issues = dict(issues)
    return report


def segment_source(
    source,
    model,
    size,
    crops,
    *,
    bidirectional,
    background,
    capture_time_scale=None,
    tile_size=None,
):
    factor = validate_time_scale(capture_time_scale)
    if source.suffix.lower() == ".jsonl":
        return segment_recording(_read_track(source), capture_time_scale)

    from .tracking import track_video

    return segment_recording(
        track_video(
            source,
            model,
            size,
            crops,
            bidirectional=bidirectional,
            background=background,
            **({"capture_time_scale": factor} if factor != 1 else {}),
            **({"tile_size": tile_size} if tile_size is not None else {}),
        ),
        capture_time_scale,
    )
