from collections.abc import Iterator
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


def frames(
    source: av.container.InputContainer, stream: av.VideoStream
) -> Iterator[Frame]:
    previous = None
    rate = stream.base_rate or stream.average_rate
    for i, raw in enumerate(source.decode(stream)):
        t = raw.pts * raw.time_base if raw.pts is not None else None
        flags = ["corrupt"] if raw.is_corrupt else []
        if t is None:
            flags.append("missing_timestamp")
        elif previous is not None:
            if t <= previous:
                flags.append("non_increasing_timestamp")
            elif rate and (t - previous) * rate > 1.5:
                flags.append("possible_gap")
        previous = t
        yield Frame(i, raw.pts, t, raw.to_ndarray(format="rgb24"), raw.rotation, flags)


def video_stream(source: av.container.InputContainer) -> av.VideoStream:
    stream = source.streams.best("video")
    if stream is None:
        raise ValueError("No video stream found")
    return stream


def read_frames(path: Path) -> Iterator[Frame]:
    """Reopen the file for each independent analysis pass."""
    with av.open(str(path)) as source:
        yield from frames(source, video_stream(source))


def sample_frames(path: Path, count: int) -> Iterator[Frame]:
    """Two sequential passes. Count actual frames, convert only chosen frames to RGB."""
    if count < 1:
        raise ValueError("Expected a positive sample count")
    if not path.is_file():
        raise ValueError(f"Expected a local video file: {path}")
    first = None
    total = 0
    with av.open(str(path)) as source:
        stream = video_stream(source)
        for raw in source.decode(stream):
            geometry = (raw.width, raw.height, raw.rotation)
            if first is None:
                first = geometry
            elif geometry != first:
                raise ValueError(
                    "Frame dimensions or orientation changed during recording"
                )
            total += 1
    if not total:
        raise ValueError("No decodable video frames")
    indices = set(np.linspace(0, total - 1, min(count, total)).round().astype(int))
    with av.open(str(path)) as source:
        for index, raw in enumerate(source.decode(video_stream(source))):
            if index not in indices:
                continue
            indices.remove(index)
            timestamp = raw.pts * raw.time_base if raw.pts is not None else None
            flags = ["corrupt"] if raw.is_corrupt else []
            yield Frame(
                index,
                raw.pts,
                timestamp,
                raw.to_ndarray(format="rgb24"),
                raw.rotation,
                flags,
            )
    if indices:
        raise ValueError("Recording changed between decoding passes")
