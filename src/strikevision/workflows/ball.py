"""Run detector inference, retaining all candidates for later tracking."""

import math
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import visualization
from ..ingestion import read_photo
from ..schemas import BallFrame
from . import detect_frames


@lru_cache(maxsize=1)
def _detector(model, confidence, size):
    from ..detection.ball import BallDetector

    return BallDetector(model, confidence, size=size)


def _detect(rgb, model, confidence, size, tile_size):
    detector = _detector(model, confidence, size)
    full = detector.detect(rgb)
    if full or tile_size is None:
        return full

    return detect_tiles(detector, rgb, tile_size, confidence)


def detect_tiles(detector, rgb, tile_size, confidence):
    from .tracking import detect_crop

    # Retry misses in overlapping native crops, retaining competing balls
    # and suppressing only repeated observations in the overlap.
    def starts(length):
        extent = max(0, length - tile_size)
        count = 1 + math.ceil(extent / (0.8 * tile_size))
        return np.linspace(0, extent, count, dtype=int)

    candidates = []
    for y in starts(rgb.shape[0]):
        for x in starts(rgb.shape[1]):
            box = (x, y, x + tile_size, y + tile_size)
            candidates.extend(detect_crop(detector, rgb, box, threshold=confidence))
    unique = []
    for ball in sorted(candidates, key=lambda b: b.confidence, reverse=True):
        a, b, c, d = ball.box_xyxy
        if all(
            math.dist(ball.center, other.center) > 0.5 * min(c - a, d - b)
            for other in unique
        ):
            unique.append(ball)
    return unique


def inspect_ball(
    photo: Path, model: Path, confidence: float, debug: Path | None = None
) -> BallFrame:
    from ..detection.ball import BallDetector

    rgb = np.asarray(read_photo(photo))
    report = BallFrame(
        frame_index=0,
        timestamp_s=None,
        flags=[],
        width=rgb.shape[1],
        height=rgb.shape[0],
        candidates=BallDetector(model, confidence).detect(rgb),
    )
    if debug:
        debug.mkdir(parents=True)
        visualization.draw_balls(rgb, report, debug)
        visualization.save_report(debug / "ball.json", report)
    return report


def video_balls(
    path: Path,
    model: Path,
    confidence: float,
    debug: Path | None = None,
    *,
    size: int = 640,
    tile_size: int | None = None,
) -> Iterator[BallFrame]:
    from ..ingestion.video import read_frames

    if tile_size is not None and tile_size < 128:
        raise ValueError("Expected a tile size of at least 128 pixels")
    for frame, rgb, candidates in detect_frames(
        read_frames(path), _detect, model, confidence, size, tile_size, debug=debug
    ):
        report = BallFrame(
            frame_index=frame.index,
            flags=frame.flags,
            timestamp_s=frame.timestamp,
            width=rgb.shape[1],
            height=rgb.shape[0],
            candidates=candidates or [],
        )
        if debug and candidates:
            visualization.draw_balls(rgb, report, debug)
        yield report
