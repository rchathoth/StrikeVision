"""Stream a single confirmed track, suppressing isolated proposals."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import isfinite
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


def _process(
    model, size, rgb, index, t, flags, crops, background, time_scale, tile_size=None
):
    from ..detection.width import transverse_width

    h, w = rgb.shape[:2]
    if "geometry_change" in flags:
        # A 180° turn can preserve dimensions. Discard both motion models.
        _setup.cache_clear()
    detector, tracker, scene = _setup(model, size, w, h)
    if "geometry_change" in flags:
        tracker.track_id = index  # Previous IDs cannot exceed the number of frames.
    valid = not {"corrupt", "decode_error", "geometry_change"}.intersection(flags)
    candidates = detector.detect(rgb) if valid else []

    def crop(box):
        return detect_crop(detector, rgb, box)

    if "possible_gap" in flags:
        tracker.step(None, [])
    timed = t * time_scale if valid and t is not None else None
    # A crop centered on a previous prediction cannot acquire the first
    # small ball. Allow a native tile pass until three frames confirm it.
    tiled = (
        tile_size is not None
        and tile_size < max(h, w)
        and timed is not None
        and not candidates
        and (not tracker.active or tracker.hits < CONFIRM_COUNT)
    )
    if tiled:
        from .ball import detect_tiles

        candidates = detect_tiles(detector, rgb, tile_size, detector.confidence)
    point = tracker.step(timed, candidates, crop if valid and crops else None)
    if tiled and point.source == "full":
        point.source = "crop"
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
        crop_attempted=tiled or tracker.crop_attempted,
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
    path,
    model,
    size=960,
    crops=True,
    *,
    bidirectional=True,
    background=True,
    capture_time_scale: float = 1.0,
    tile_size: int | None = None,
):
    from ..ingestion.video import frames, open_video

    if tile_size is not None and tile_size < 128:
        raise ValueError("Expected a tile size of at least 128 pixels")
    if not isfinite(capture_time_scale) or capture_time_scale <= 0:
        raise ValueError("Capture time scale must be positive and finite")

    with (
        open_video(path, local=True) as (src, stream),
        ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool,
    ):

        def results():
            for frame in frames(src, stream, fixed=False):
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
                    capture_time_scale,
                    tile_size,
                ).result()

        rows = confirmed(results())
        yield from (
            smooth_gaps(rows, capture_time_scale=capture_time_scale)
            if bidirectional
            else rows
        )
