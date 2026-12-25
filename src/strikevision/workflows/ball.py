"""Run inference once per image, retaining all candidates for later tracking."""

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import visualization
from ..ingestion import read_photo
from ..schemas import BallFrame
from . import detect_frames


@lru_cache(maxsize=1)
def _detector(model, confidence):
    from ..detection.ball import BallDetector

    return BallDetector(model, confidence)


def _detect(rgb, model, confidence):
    return _detector(model, confidence).detect(rgb)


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
    path: Path, model: Path, confidence: float, debug: Path | None = None
) -> Iterator[BallFrame]:
    from ..ingestion.video import read_frames

    for frame, rgb, candidates in detect_frames(
        read_frames(path), _detect, model, confidence, debug=debug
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
