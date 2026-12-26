"""Stream a single confirmed track, suppressing isolated proposals."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context

import numpy as np

from ..schemas import TrackedFrame, TrackPoint
from ..tracking.backward import smooth_gaps
from ..tracking.ball import CONFIRM_COUNT, BallTracker


def detect_crop(detector, rgb, box, *, threshold=0.1):
    left, top, right, bottom = box
    results = []
    for ball in detector.detect(rgb[top:bottom, left:right], threshold=threshold):
        if ball.measurement == "clipped":
            continue
        x, y = ball.center
        results.append(
            ball.model_copy(
                update={
                    "box_xyxy": tuple(
                        v + d
                        for v, d in zip(
                            ball.box_xyxy, (left, top, left, top), strict=True
                        )
                    ),
                    "center": (x + left, y + top),
                }
            )
        )
    return results


@lru_cache(maxsize=1)
def _setup(model, size, width, height):
    from ..detection.background import Background
    from ..detection.ball import BallDetector

    return BallDetector(model, size=size), BallTracker(width, height), Background()


def _process(model, size, rgb, index, t, flags, crops, background):
    from ..detection.width import transverse_width

    h, w = rgb.shape[:2]
    detector, tracker, scene = _setup(model, size, w, h)
    valid = "corrupt" not in flags
    candidates = detector.detect(rgb) if valid else []

    def crop(box):
        return detect_crop(detector, rgb, box)

    point = tracker.step(t, candidates, crop if valid and crops else None)
    if point.observation and point.observation.diameter_px is None:
        point.transverse_width_px = transverse_width(
            rgb, point.observation, tracker.velocity
        )
    if valid and background:
        point = scene.update(rgb, tracker.track_id if tracker.active else None, point)
    return TrackedFrame(
        frame_index=index,
        timestamp_s=t,
        flags=flags,
        width=w,
        height=h,
        track_id=tracker.track_id if tracker.active else None,
        point=point,
        crop_attempted=tracker.crop_attempted,
    )


def confirmed(rows):
    """Hold new tracks for three observations, retaining original timestamps."""
    pending = []
    confirmed_id = None
    for row in rows:
        if pending and row.track_id != pending[0].track_id:
            for item in pending:
                item.track_id = None
                item.point = TrackPoint(source="missing")
                yield item
            pending.clear()
        if row.track_id is None or row.track_id == confirmed_id:
            yield row
            continue
        pending.append(row)
        if len(pending) >= CONFIRM_COUNT:
            confirmed_id = row.track_id
            yield from pending
            pending.clear()
    for item in pending:
        item.track_id = None
        item.point = TrackPoint(source="missing")
        yield item


def track_video(
    path, model, size=960, crops=True, *, bidirectional=True, background=True
):
    from ..ingestion.video import frames, open_video

    with (
        open_video(path, local=True) as (src, stream),
        ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool,
    ):

        def results():
            for frame in frames(src, stream, fixed=True):
                t = float(frame.timestamp) if frame.timestamp is not None else None
                rgb = np.ascontiguousarray(frame.upright())
                yield pool.submit(
                    _process,
                    model,
                    size,
                    rgb,
                    frame.index,
                    t,
                    frame.flags,
                    crops,
                    background,
                ).result()

        rows = confirmed(results())
        yield from smooth_gaps(rows) if bidirectional else rows
