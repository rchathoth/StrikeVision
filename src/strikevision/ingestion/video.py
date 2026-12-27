from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from statistics import median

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


_AFTER_DAMAGE = object()


def _timestamp(raw):
    return raw.pts * raw.time_base if raw.pts is not None and raw.time_base else None


def _frame(index, raw):
    flags = []
    if raw.is_corrupt or getattr(raw, "decode_error_flags", 0):
        flags.append("corrupt")
    if getattr(raw, "opaque", None) is _AFTER_DAMAGE:
        flags.append("decode_error")
    return Frame(
        index,
        raw.pts,
        _timestamp(raw),
        raw.to_ndarray(format="rgb24"),
        raw.rotation,
        flags,
    )


def _geometry(raw):
    if min(raw.width, raw.height) <= 0:
        raise ValueError("Expected positive frame dimensions")
    if raw.rotation % 90:
        raise ValueError("Unsupported display rotation")
    return raw.width, raw.height, raw.rotation % 360


def fixed_geometry(decoded):
    """Validate every decoded frame, even when only a few will be sampled."""
    first = None
    for raw in decoded:
        geometry = _geometry(raw)
        if first is None:
            first = geometry
        elif geometry != first:
            raise ValueError("Frame dimensions or orientation changed during recording")
        yield raw
    if first is None:
        raise ValueError("No decodable video frames")


def _decode_packets(source, stream):
    # A failed packet need not correspond to one presentation frame. Mark the
    # next actual decoded frame as a discontinuity without fabricating a PTS.
    damaged = False
    previous = None
    try:
        for packet in source.demux(stream):
            try:
                decoded = packet.decode()
            except av.error.InvalidDataError:
                damaged = True
                continue
            damaged |= packet.is_corrupt
            for raw in decoded:
                if previous is not None:
                    yield previous
                if damaged:
                    raw.opaque = _AFTER_DAMAGE
                    damaged = False
                previous = raw
    except av.error.InvalidDataError:
        damaged = True
    # A truncated tail still leaves an analyzable prefix. The one-frame
    # lookahead permits marking its endpoint without inventing a new frame.
    if previous is not None:
        if damaged:
            previous.opaque = _AFTER_DAMAGE
        yield previous


def decoded_frames(source, stream):
    """Use identical decoded indices for tracking and both goal sampling passes."""
    return fixed_geometry(_decode_packets(source, stream))


def frames(source, stream, *, fixed=True, issues=None) -> Iterator[Frame]:
    """Keep a bounded neighborhood of PTS intervals, not a full video in memory.

    FFmpeg's base rate can be a common tick frequency rather than an observed
    cadence. An isolated long interval is a possible gap. Recurring intervals
    (including alternating cadences) are evidence of variable frame timing.
    """
    decoded = (
        decoded_frames(source, stream) if fixed else _decode_packets(source, stream)
    )
    history = deque(maxlen=4)
    pending = deque()

    previous_geometry = None

    def emit():
        nonlocal previous_geometry
        index, raw, delta = pending.popleft()
        geometry = _geometry(raw)
        frame = _frame(index, raw)
        if previous_geometry is not None and previous_geometry != geometry:
            frame.flags.append("geometry_change")
            history.clear()
        previous_geometry = geometry
        if frame.timestamp is None:
            frame.flags.append("missing_timestamp")
        elif delta is not None:
            if delta <= 0:
                frame.flags.append("non_increasing_timestamp")
            else:
                neighbors = list(history) + [d for _, _, d in pending if d and d > 0]
                # Allow normal timestamp quantization and minor clock jitter.
                close = max(raw.time_base, delta / 20)
                recurs = any(abs(d - delta) <= close for d in neighbors)
                if neighbors and delta > 1.5 * median(neighbors) and not recurs:
                    frame.flags.append("possible_gap")
                elif (
                    issues is not None
                    and history
                    and recurs
                    and abs(delta - history[-1]) > close
                ):
                    issues["variable_cadence"] += 1
                if "possible_gap" not in frame.flags:
                    history.append(delta)
        if delta is None or delta <= 0:
            history.clear()
        return frame

    previous = None
    for index, raw in enumerate(decoded):
        timestamp = _timestamp(raw)
        delta = (
            timestamp - previous
            if timestamp is not None and previous is not None
            else None
        )
        previous = timestamp
        pending.append((index, raw, delta))
        if len(pending) > 4:
            yield emit()
    while pending:
        yield emit()
    if previous_geometry is None:
        raise ValueError("No decodable video frames")


@contextmanager
def open_video(path: Path, *, local=False):
    if local and not path.is_file():
        raise ValueError(f"Expected a local video file: {path}")
    with av.open(str(path)) as source:
        stream = source.streams.best("video")
        if stream is None:
            raise ValueError("No video stream found")
        yield source, stream


def read_frames(path: Path, *, fixed=True) -> Iterator[Frame]:
    """Reopen the file for each independent analysis pass."""
    with open_video(path, local=True) as (source, stream):
        yield from frames(source, stream, fixed=fixed)


def sample_frames(path: Path, count: int) -> Iterator[Frame]:
    """Two sequential passes. Count actual frames, convert only chosen frames to RGB."""
    if count < 1:
        raise ValueError("Expected a positive sample count")
    with open_video(path, local=True) as (source, stream):
        total = sum(1 for _ in decoded_frames(source, stream))
    indices = set(np.linspace(0, total - 1, min(count, total)).round().astype(int))
    with open_video(path, local=True) as (source, stream):
        for index, raw in enumerate(decoded_frames(source, stream)):
            if index in indices:
                indices.remove(index)
                yield _frame(index, raw)
    if indices or index + 1 != total:
        raise ValueError("Recording changed between decoding passes")
