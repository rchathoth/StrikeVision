"""Run inference once per image, retaining all candidates for later tracking."""

from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from strikevision.schemas.ball import BallFrame


def _review(rgb, report, debug):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    for ball in report.candidates:
        draw.rectangle(ball.box_xyxy, outline="orange", width=2)
        x, y = ball.center
        if ball.diameter_px:
            r = ball.diameter_px / 2
            draw.ellipse((x - r, y - r, x + r, y + r), outline="lime", width=2)
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="red")
    image.save(debug / f"frame-{report.frame_index}.png")


def inspect_ball(
    photo: Path, model: Path, confidence: float, debug: Path | None = None
):
    from strikevision.detection.ball import BallDetector

    with Image.open(photo) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    report = BallFrame(
        frame_index=0,
        timestamp_s=None,
        flags=[],
        width=rgb.shape[1],
        height=rgb.shape[0],
        candidates=BallDetector(model, confidence).detect(rgb),
    )
    if debug:
        debug.mkdir(parents=True, exist_ok=False)
        _review(rgb, report, debug)
        (debug / "ball.json").write_text(report.model_dump_json(indent=2) + "\n")
    return report


# Isolate OpenCV from PyAV on macOS and load weights once per worker.
@lru_cache(maxsize=1)
def _detector(model, confidence):
    from strikevision.detection.ball import BallDetector

    return BallDetector(model, confidence)


def _detect(rgb, model, confidence):
    return _detector(model, confidence).detect(rgb)


def video_balls(
    path: Path, model: Path, confidence: float, debug: Path | None = None
) -> Iterator[BallFrame]:
    from strikevision.ingestion.video import read_frames

    if debug:
        debug.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        seen = False
        for frame in read_frames(path):
            seen = True
            rgb = np.ascontiguousarray(frame.upright())
            candidates = []
            if "corrupt" not in frame.flags:
                candidates = pool.submit(_detect, rgb, model, confidence).result()
            report = BallFrame(
                frame_index=frame.index,
                flags=frame.flags,
                timestamp_s=float(frame.timestamp)
                if frame.timestamp is not None
                else None,
                width=rgb.shape[1],
                height=rgb.shape[0],
                candidates=candidates,
            )
            if debug and candidates:
                _review(rgb, report, debug)
            yield report
        if not seen:
            raise ValueError("No decoded video frames")
