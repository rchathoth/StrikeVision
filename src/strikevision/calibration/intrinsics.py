"""Initial pinhole intrinsics for a fixed camera, before geometric refinement."""

import math
from fractions import Fraction

from ..schemas import EstimatedIntrinsics, UnavailableIntrinsics

_FULL_FRAME_DIAGONAL_MM = math.hypot(36, 24)


def estimate_intrinsics(
    width: int,
    height: int,
    *,
    focal_length_35mm_equivalent_mm: float | None,
    rotation_ccw: int = 0,
    sample_aspect_ratio: Fraction | None = None,
) -> EstimatedIntrinsics | UnavailableIntrinsics:
    """Use decoded dimensions and the equivalent diagonal field of view.

    The returned matrix maps camera rays to upright detector pixels. Physical
    focal length alone gives no pixel scale without the active sensor dimensions.
    """
    if width <= 0 or height <= 0:
        raise ValueError("Expected positive decoded dimensions")
    if rotation_ccw % 90:
        return UnavailableIntrinsics(reason="unsupported_rotation")
    equivalent = focal_length_35mm_equivalent_mm
    if equivalent is None:
        return UnavailableIntrinsics(reason="missing_35mm_equivalent")
    if not math.isfinite(equivalent) or equivalent <= 0:
        return UnavailableIntrinsics(reason="invalid_focal_length")

    # Pixel width / pixel height. FFmpeg uses 0/1 for unspecified (assume square).
    aspect = float(sample_aspect_ratio or 1)
    if not math.isfinite(aspect) or aspect <= 0:
        return UnavailableIntrinsics(reason="invalid_pixel_aspect_ratio")
    diagonal = math.hypot(width * aspect, height)
    fy = equivalent * (diagonal / _FULL_FRAME_DIAGONAL_MM)
    fx = fy / aspect
    if not (0 < fx < math.inf and 0 < fy < math.inf):
        return UnavailableIntrinsics(reason="invalid_focal_length")

    if rotation_ccw % 180:
        width, height = height, width
        fx, fy = fy, fx
    return EstimatedIntrinsics(
        width=width,
        height=height,
        matrix=((fx, 0, width / 2), (0, fy, height / 2), (0, 0, 1)),
    )
