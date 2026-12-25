"""Shared video inference for goal and ball workflows."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np


def detect_frames(frames, detect, *args, debug: Path | None):
    """Keep OpenCV separate from PyAV on macOS. Reuse one worker per video."""
    if debug:
        debug.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        seen = False
        for frame in frames:
            seen = True
            rgb = np.ascontiguousarray(frame.upright())
            result = None
            if "corrupt" not in frame.flags:
                result = pool.submit(detect, rgb, *args).result()
            yield frame, rgb, result
        if not seen:
            raise ValueError("No decoded video frames")
