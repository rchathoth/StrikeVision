"""Locate a goal in a photo or combine observations from a stationary video."""

from pathlib import Path

import numpy as np

from .. import visualization
from ..detection.consensus import consensus
from ..ingestion import read_photo
from ..schemas import GoalSample, Method
from . import detect_frames


def inspect_goal(photo: Path, method: Method, debug: Path | None = None):
    from ..detection.goal import detect_goal

    image = read_photo(photo)
    diagnostics = {} if debug else None
    report, segments = detect_goal(np.asarray(image), method, diagnostics=diagnostics)
    if debug:
        debug.mkdir(parents=True)
        visualization.draw_goal(image, segments, diagnostics, report.opening, debug)
        visualization.save_report(debug / "goal.json", report)
    return report


def _detect(rgb, method):
    from ..detection.goal import detect_goal

    return detect_goal(rgb, Method(method))[0]


def inspect_video_goal(
    path: Path, method: str = "lsd", count: int = 10, debug: Path | None = None
):
    from ..ingestion.video import sample_frames

    if count < 3:
        raise ValueError("Consensus needs at least three requested frames")
    samples = []
    frames = sample_frames(path, count)
    for frame, rgb, report in detect_frames(frames, _detect, method, debug=debug):
        sample = GoalSample(frame_index=frame.index, detection=report)
        samples.append(sample)
        if debug:
            visualization.draw_sample(rgb, sample, debug)
    result = consensus(samples, rgb.shape[1], rgb.shape[0])
    if debug:
        visualization.save_report(debug / "goal.json", result)
        if result.opening:
            visualization.draw_consensus(result, debug)
    return result
