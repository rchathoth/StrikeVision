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
