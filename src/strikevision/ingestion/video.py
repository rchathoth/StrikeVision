from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np


@dataclass
class Frame:
    index: int
    pts: int | None
    timestamp: Fraction | None
    rgb: np.ndarray
    rotation_ccw: int
    flags: list[str]

    def upright(self) -> np.ndarray:
        if self.rotation_ccw % 90:
            raise ValueError("Unsupported display rotation")
        return np.rot90(self.rgb, self.rotation_ccw // 90)


def _frame(index, raw):
    timestamp = raw.pts * raw.time_base if raw.pts is not None else None
    flags = ["corrupt"] if raw.is_corrupt else []
    return Frame(
        index, raw.pts, timestamp, raw.to_ndarray(format="rgb24"), raw.rotation, flags
    )


def fixed_geometry(decoded):
    """Validate every decoded frame, even when only a few will be sampled."""
    first = None
    for raw in decoded:
        geometry = (raw.width, raw.height, raw.rotation)
        if first is None:
            first = geometry
        elif geometry != first:
            raise ValueError("Frame dimensions or orientation changed during recording")
        yield raw
    if first is None:
        raise ValueError("No decodable video frames")


def frames(source, stream, *, fixed=False) -> Iterator[Frame]:
    rate = stream.base_rate or stream.average_rate
    decoded = source.decode(stream)
    if fixed:
        decoded = fixed_geometry(decoded)
    previous = None
    for i, raw in enumerate(decoded):
        frame = _frame(i, raw)
        t = frame.timestamp
        if t is None:
            frame.flags.append("missing_timestamp")
        elif previous is not None:
            if t <= previous:
                frame.flags.append("non_increasing_timestamp")
            elif rate and (t - previous) * rate > 1.5:
                frame.flags.append("possible_gap")
        previous = t
        yield frame


@contextmanager
def open_video(path: Path, *, local=False):
    if local and not path.is_file():
        raise ValueError(f"Expected a local video file: {path}")
    with av.open(str(path)) as source:
        stream = source.streams.best("video")
        if stream is None:
            raise ValueError("No video stream found")
        yield source, stream


def read_frames(path: Path) -> Iterator[Frame]:
    """Reopen the file for each independent analysis pass."""
    with open_video(path) as (source, stream):
        yield from frames(source, stream)


def sample_frames(path: Path, count: int) -> Iterator[Frame]:
    """Two sequential passes. Count actual frames, convert only chosen frames to RGB."""
    if count < 1:
        raise ValueError("Expected a positive sample count")
    with open_video(path, local=True) as (source, stream):
        total = sum(1 for _ in fixed_geometry(source.decode(stream)))
    indices = set(np.linspace(0, total - 1, min(count, total)).round().astype(int))
    with open_video(path) as (source, stream):
        for index, raw in enumerate(source.decode(stream)):
            if index in indices:
                indices.remove(index)
                yield _frame(index, raw)
    if indices:
        raise ValueError("Recording changed between decoding passes")
