"""Read optional camera tags, including QuickTime video-track metadata PyAV skips."""

import math
import re
from dataclasses import dataclass
from mmap import ACCESS_READ, mmap
from pathlib import Path
from struct import unpack_from

_CAMERA = "com.apple.quicktime.camera."
_LENS = _CAMERA + "lens_model"
_EQUIVALENT = _CAMERA + "focal_length.35mm_equivalent"
_KEYS = {_LENS, _EQUIVALENT, _CAMERA + "lens_irisfnumber"}


@dataclass(frozen=True)
class CameraMetadata:
    tags: dict[str, str]
    physical_focal_length_mm: float | None
    focal_length_35mm_equivalent_mm: float | None


def _boxes(data, start, end):
    """Yield type and payload bounds without copying media or crossing the parent."""
    while start + 8 <= end:
        size, kind = unpack_from(">I4s", data, start)
        payload = start + 8
        if size == 1:
            if payload + 8 > end:
                return
            size = unpack_from(">Q", data, payload)[0]
            payload += 8
        elif size == 0:
            size = end - start
        if not payload <= start + size <= end:
            return
        yield kind, payload, start + size
        start += size


def _metadata(data, start, end):
    # ISO meta includes version/flags before its children. QuickTime omits them.
    if data[start : start + 4] == bytes(4):
        start += 4
    tables = {
        kind: (lo, hi)
        for kind, lo, hi in _boxes(data, start, end)
        if kind in (b"keys", b"ilst")
    }
    if b"keys" not in tables or b"ilst" not in tables:
        return {}

    # ilst item types are one-based indices into keys, including unknown entries.
    lo, hi = tables[b"keys"]
    if hi - lo < 8:
        return {}
    count = unpack_from(">I", data, lo + 4)[0]
    names = {}
    for index, (namespace, a, b) in enumerate(_boxes(data, lo + 8, hi), 1):
        if index > count:
            break
        if namespace == b"mdta" and b - a <= 128:
            name = data[a:b].decode("utf-8", errors="replace")
            if name in _KEYS:
                names[index] = name

    tags = {}
    for key, lo, hi in _boxes(data, *tables[b"ilst"]):
        name = names.get(int.from_bytes(key, "big"))
        if not name:
            continue
        for kind, a, b in _boxes(data, lo, hi):
            # data starts with the UTF-8 type indicator and a four-byte locale.
            if kind == b"data" and 8 < b - a <= 4096 and data[a : a + 4] == b"\0\0\0\1":
                tags[name] = (
                    data[a + 8 : b].decode("utf-8", errors="replace").strip("\0 ")
                )
                break
    return tags


def _children(data, bounds, kind):
    for box, start, end in _boxes(data, *bounds):
        if box == kind:
            yield start, end


def _track_id(data, track):
    for start, end in _children(data, track, b"tkhd"):
        if start == end or data[start] not in (0, 1):
            return None
        # Version 1 uses 64-bit creation and modification timestamps.
        offset = start + (20 if data[start] == 1 else 12)
        if offset + 4 <= end:
            return unpack_from(">I", data, offset)[0]
    return None


def _track_tags(data, track_id):
    for movie in _children(data, (0, len(data)), b"moov"):
        for track in _children(data, movie, b"trak"):
            if _track_id(data, track) == track_id:
                for meta in _children(data, track, b"meta"):
                    return _metadata(data, *meta)
    return {}


def _millimetres(match):
    if match:
        value = float(match[1])
        if math.isfinite(value) and value > 0:
            return value
    return None


def read_camera_metadata(path: Path, source, stream) -> CameraMetadata:
    keys = ("camera", "make", "model", "lens", "focal")
    tags = {
        k: v
        for k, v in (source.metadata | stream.metadata).items()
        if any(key in k.lower() for key in keys)
    }
    if "mov" in source.format.name.split(","):
        try:
            with (
                path.open("rb") as file,
                mmap(file.fileno(), 0, access=ACCESS_READ) as data,
            ):
                tags.update(_track_tags(data, stream.id))
        except (OSError, ValueError, OverflowError):
            # Optional metadata must not prevent inspection of a decodable video.
            pass
    physical = re.search(
        r"(?:^|\s)([0-9]+(?:\.[0-9]+)?)\s*mm\b", tags.get(_LENS, ""), re.IGNORECASE
    )
    equivalent = re.fullmatch(
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:mm)?",
        tags.get(_EQUIVALENT, "").strip(),
        re.IGNORECASE,
    )
    return CameraMetadata(tags, _millimetres(physical), _millimetres(equivalent))
