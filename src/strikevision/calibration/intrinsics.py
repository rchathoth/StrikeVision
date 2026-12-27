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
    # Pixel width / pixel height. FFmpeg uses 0/1 for unspecified (assume square).
    aspect = float(sample_aspect_ratio or 1)
    if not math.isfinite(aspect) or aspect <= 0:
        return UnavailableIntrinsics(reason="invalid_pixel_aspect_ratio")
    equivalent = focal_length_35mm_equivalent_mm
    if equivalent is None:
        return UnavailableIntrinsics(reason="missing_35mm_equivalent")
    if not math.isfinite(equivalent) or equivalent <= 0:
        return UnavailableIntrinsics(reason="invalid_focal_length")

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


def _goal_seed(opening, width, height, goal_width_m, goal_height_m, aspect):
    """Metric homography seed. The optical axis is assumed to pass through center."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    from .pose import goal_points

    pixels = np.asarray(opening.polygon())
    if not (
        np.isfinite(pixels).all()
        and (pixels >= 0).all()
        and (pixels < [width, height]).all()
    ):
        raise ValueError("Opening outside upright frame")
    delta = np.roll(pixels, -1, axis=0) - pixels
    turns = delta[:, 0] * np.roll(delta[:, 1], -1) - delta[:, 1] * np.roll(
        delta[:, 0], -1
    )
    if np.any(turns <= 0):
        raise ValueError("Expected clockwise convex goal corners")
    objects = goal_points(goal_width_m, goal_height_m) * [1, -1, 1]
    plane = np.column_stack((objects[:, :2], np.ones(4)))
    target = (pixels - [width / 2, height / 2]) * [aspect, 1]
    # Solve h33=1, so the homography is defined at the goal-line midpoint.
    rows = np.zeros((8, 8))
    rows[::2, :3] = rows[1::2, 3:6] = plane
    rows[:, 6:] = -target.ravel()[:, None] * np.repeat(plane[:, :2], 2, axis=0)
    h = np.r_[np.linalg.solve(rows, target.ravel()), 1].reshape(3, 3)
    # First two columns of K^-1 H must be orthogonal and equally long.
    a, b = h[:, :2].T
    coeff = np.array([2 * a[2] * b[2], a[2] ** 2 - b[2] ** 2])
    rhs = np.array([-2 * (a[:2] @ b[:2]), b[:2] @ b[:2] - a[:2] @ a[:2]])
    squared = (coeff @ rhs) / (coeff @ coeff) if coeff.any() else 0
    # A frontal view has no unique focal. Use a numerical starting point only,
    # with no prior or accepted estimate until the fit is independently constrained.
    diagonal = math.hypot(width * aspect, height)
    focal = math.sqrt(squared) if squared > 0 else diagonal / 2
    basis = h / np.array([focal, focal, 1])[:, None]
    basis /= np.linalg.norm(basis[:, :2], axis=0).mean()
    rotation = Rotation.from_matrix(
        np.column_stack((basis[:, :2], np.cross(*basis[:, :2].T)))
    )
    return objects, pixels, rotation, basis[:, 2], focal


def goal_intrinsics(
    opening,
    width,
    height,
    *,
    goal_width_m,
    goal_height_m,
    pixel_aspect_ratio=1.0,
    corner_jitter_px=None,
) -> EstimatedIntrinsics | None:
    """Recover focal from a known rectangle only when corner noise permits it."""
    import numpy as np
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    aspect = pixel_aspect_ratio
    if opening is None or min(width, height) <= 0 or not 0 < aspect < math.inf:
        return None
    try:
        objects, pixels, rotation, translation, focal = _goal_seed(
            opening, width, height, goal_width_m, goal_height_m, aspect
        )

        def residual(p):
            camera = Rotation.from_rotvec(p[:3]).apply(objects) + p[3:6]
            xy = camera[:, :2] / np.maximum(1e-8, camera[:, 2:])
            return (
                xy * [p[6] / aspect, p[6]] + [width / 2, height / 2] - pixels
            ).ravel()

        fit = least_squares(
            residual,
            np.r_[rotation.as_rotvec(), translation, focal],
            x_scale="jac",
            max_nfev=100,
        )
        _, values, vt = np.linalg.svd(fit.jac, full_matrices=False)
        if (
            not fit.success
            or values[-1] <= 1e-10 * values[0]
            or np.sqrt(fit.cost / 2) > 3
        ):
            return None
        fy = fit.x[6]
        # One residual degree of freedom. Inflate the provisional corner floor
        # when the four measured corners disagree with a pinhole rectangle.
        sigma = max(math.hypot(0.8, corner_jitter_px or 0), math.sqrt(2 * fit.cost))
        focal_std = sigma * np.linalg.norm(vt[:, 6] / values)
        center = -Rotation.from_rotvec(fit.x[:3]).inv().apply(fit.x[3:6])
        if not (center[1] < 0 and center[2] < 0 and focal_std <= 0.15 * fy):
            return None
        return EstimatedIntrinsics(
            width=width,
            height=height,
            method="goal_geometry",
            matrix=((fy / aspect, 0, width / 2), (0, fy, height / 2), (0, 0, 1)),
        )
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return None
