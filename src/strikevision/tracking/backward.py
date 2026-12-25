"""A bounded reverse Kalman pass over gaps between detector observations."""

import itertools
from math import dist

from .ball import CONFIRM_COUNT, MAX_GAP_S, BallTracker, extent

LOOKAHEAD = 6


def _continuous(a, b):
    return (
        a.track_id is not None
        and b.track_id is not None
        and a.frame_index + 1 == b.frame_index
        and a.timestamp_s is not None
        and b.timestamp_s is not None
        and 0 < b.timestamp_s - a.timestamp_s <= MAX_GAP_S
        and (a.width, a.height) == (b.width, b.height)
        and not {"possible_gap", "corrupt"}.intersection(a.flags + b.flags)
    )


def _revise(left, gap, future):
    if left is None or len(future) < CONFIRM_COUNT:
        return
    right = future[0]
    sequence = [left, *gap, *future]
    if any(not _continuous(a, b) for a, b in itertools.pairwise(sequence)):
        return
    if any(frame.track_id != left.track_id for frame in gap):
        return
    if any(frame.track_id != right.track_id for frame in future):
        return
    if gap[-1].timestamp_s - left.timestamp_s > MAX_GAP_S:
        return

    reverse = BallTracker(right.width, right.height)
    for frame in reversed(future):
        reverse.step(-frame.timestamp_s, [frame.point.observation])
    if reverse.track_id != 1 or not reverse.active:
        return
    scale = extent(left.point.observation)
    if not 0.5 <= extent(right.point.observation) / scale <= 2:
        return
    forecasts = []
    for frame in reversed(gap):
        forecast = reverse.step(-frame.timestamp_s, []).center
        forward = frame.point.forward_center or frame.point.center
        if forecast is None or forward is None or dist(forward, forecast) > 1.5 * scale:
            return
        forecasts.append(forecast)
    # The forward filter can expire one sample before reacquisition. Require
    # close agreement at the start of that gap and preserve both track IDs.
    if (
        left.track_id != right.track_id
        and dist(gap[0].point.center, forecasts[-1]) > 0.5 * scale
    ):
        return
    for frame, forecast in zip(gap, reversed(forecasts), strict=True):
        if frame.point.source != "predicted":
            continue
        forward = frame.point.center
        fraction = (frame.timestamp_s - left.timestamp_s) / (
            right.timestamp_s - left.timestamp_s
        )
        center = tuple(
            a + (b - a) * fraction for a, b in zip(forward, forecast, strict=True)
        )
        frame.point = frame.point.model_copy(
            update={
                "center": center,
                "forward_center": forward,
                "source": "bidirectional",
            }
        )


def smooth_gaps(rows):
    """Hold only the gap and at most six future observations, never RGB."""
    rows = iter(rows)
    left = None
    row = next(rows, None)
    while row is not None:
        if row.point.source not in {"predicted", "foreground"}:
            left = row if row.point.observation is not None else None
            yield row
            row = next(rows, None)
            continue
        gap = []
        while row is not None and row.point.source in {"predicted", "foreground"}:
            gap.append(row)
            row = next(rows, None)
        future = []
        while (
            row is not None
            and row.point.observation is not None
            and len(future) < LOOKAHEAD
        ):
            future.append(row)
            row = next(rows, None)
        _revise(left, gap, future)
        yield from gap
        yield from future
        left = future[-1] if future else None
