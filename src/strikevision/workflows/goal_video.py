"""Sparse frame detection, with OpenCV isolated from PyAV's FFmpeg libraries."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from strikevision.detection.consensus import consensus
from strikevision.schemas.goal import GoalSample


def _detect(rgb, method):
    from strikevision.detection.goal import Method, detect_goal

    return detect_goal(rgb, Method(method))[0]


def inspect_video_goal(
    path: Path, method: str = "lsd", count: int = 10, debug: Path | None = None
):
    from strikevision.ingestion.video import sample_frames

    if count < 3:
        raise ValueError("Consensus needs at least three requested frames")
    samples = []
    if debug:
        debug.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        for frame in sample_frames(path, count):
            rgb = np.ascontiguousarray(frame.upright())
            h, w = rgb.shape[:2]
            report = None
            if "corrupt" not in frame.flags:
                report = pool.submit(_detect, rgb, method).result()
            samples.append(GoalSample(frame_index=frame.index, detection=report))
            if debug:
                image = Image.fromarray(rgb)
                if report and report.opening:
                    points = report.opening.polygon()
                    ImageDraw.Draw(image).line(
                        points + points[:1], fill="orange", width=3
                    )
                image.save(debug / f"frame-{frame.index}.png")
    result = consensus(samples, w, h)
    if debug:
        (debug / "goal.json").write_text(result.model_dump_json(indent=2) + "\n")
        if result.opening:
            points = result.opening.polygon()
            with Image.open(debug / f"frame-{result.agreeing_frames[0]}.png") as image:
                ImageDraw.Draw(image).line(points + points[:1], fill="lime", width=2)
                image.save(debug / "consensus.png")
    return result
