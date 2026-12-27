"""Segment shots from video or a saved ball track."""

from collections.abc import Iterator
from pathlib import Path

from pydantic import ValidationError

from ..schemas import TrackedFrame
from ..segmentation import segment_shots


def _read_track(path: Path) -> Iterator[TrackedFrame]:
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            try:
                yield TrackedFrame.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(f"{path}, line {number}: {exc}") from exc


def segment_source(source, model, size, crops, *, bidirectional, background):
    if source.suffix.lower() == ".jsonl":
        return segment_shots(_read_track(source))

    from .tracking import track_video

    return segment_shots(
        track_video(
            source,
            model,
            size,
            crops,
            bidirectional=bidirectional,
            background=background,
        )
    )
