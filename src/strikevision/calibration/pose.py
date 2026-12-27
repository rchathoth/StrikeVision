"""Estimate a stationary camera pose from the four upright goal-opening corners."""

import math

import numpy as np

from ..schemas import (
    CameraPose,
    EstimatedIntrinsics,
    Opening,
    PoseEstimate,
    UnavailableIntrinsics,
)

GOAL_WIDTH_M = 7.32
GOAL_HEIGHT_M = 2.44

# Provisional thresholds for native-resolution corner measurements.
_MAX_RMSE_PX = 3.0
_TIE_PX = 1.0
_DISTINCT_POSITION_M = 0.10
# StrikeVision uses X right, Y up, Z behind the goal. Use Y down for
# right-handed OpenCV object coordinates, preserving X, Z and the origin.
_FLIP_Y = np.array([1.0, -1.0, 1.0])


def goal_points(width_m: float, height_m: float) -> np.ndarray:
    """Goal-line midpoint origin, in Opening.polygon() order and world metres."""
    if not all(math.isfinite(v) and v > 0 for v in (width_m, height_m)):
        raise ValueError("Expected positive finite goal dimensions")
    half = width_m / 2
    return np.array(
        [[-half, height_m, 0], [half, height_m, 0], [half, 0, 0], [-half, 0, 0]]
    )


def _candidate(objects, pixels, k, rvec, tvec):
    import cv2

    if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
        return None
    rotation = cv2.Rodrigues(rvec)[0]
    translation = tvec.reshape(3)
    camera = objects @ rotation.T + translation
    center = (-rotation.T @ translation) * _FLIP_Y
    if not (center[1] > 0 and center[2] < 0 and np.all(camera[:, 2] > 0)):
        return None
    projected = camera @ k.T
    residual = projected[:, :2] / projected[:, 2:] - pixels
    rmse = np.sqrt(np.mean(np.sum(residual**2, axis=1)))
    if not np.isfinite(rmse) or not np.isfinite(center).all():
        return None
    return CameraPose(
        position_m=center,
        forward=rotation[2] * _FLIP_Y,
        rotation_cv=rotation,
        translation_cv_m=translation,
        reprojection_rmse_px=rmse,
    )


def _ippe(objects, pixels, k):
    import cv2

    count, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        objects, pixels, k, None, flags=cv2.SOLVEPNP_IPPE
    )
    if count and np.isfinite(rvecs).all() and np.isfinite(tvecs).all():
        return list(zip(rvecs, tvecs, strict=True))

    # IPPE can return NaNs for exactly symmetric views. Rotate only the
    # object basis in the plane and undo that change in each recovered R.
    basis = cv2.Rodrigues(np.array([0.0, 0.0, math.pi / 4]))[0]
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        objects @ basis.T, pixels, k, None, flags=cv2.SOLVEPNP_IPPE
    )
    return [
        (cv2.Rodrigues(cv2.Rodrigues(r)[0] @ basis)[0], t)
        for r, t in zip(rvecs, tvecs, strict=True)
        if np.isfinite(r).all() and np.isfinite(t).all()
    ]


def estimate_pose(
    opening: Opening | None,
    intrinsics: EstimatedIntrinsics | UnavailableIntrinsics | None,
    *,
    goal_width_m: float = GOAL_WIDTH_M,
    goal_height_m: float = GOAL_HEIGHT_M,
) -> PoseEstimate:
    """Solve both planar IPPE branches, withholding distinct near-ties."""
    objects = goal_points(goal_width_m, goal_height_m) * _FLIP_Y
    if intrinsics is None or intrinsics.matrix is None:
        return PoseEstimate(status="unavailable", reason="missing_intrinsics")
    if opening is None:
        return PoseEstimate(status="unavailable", reason="missing_opening")

    k = np.asarray(intrinsics.matrix, dtype=np.float64)
    if (
        not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or k[0, 1] != 0
        or k[1, 0] != 0
        or not np.array_equal(k[2], [0, 0, 1])
    ):
        return PoseEstimate(status="unavailable", reason="invalid_intrinsics")

    pixels = np.asarray(opening.polygon(), dtype=np.float64)
    # A convex TL, TR, BR, BL quadrilateral turns clockwise in image space.
    edges = np.roll(pixels, -1, axis=0) - pixels
    turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(
        edges[:, 0], -1
    )
    if (
        not np.isfinite(pixels).all()
        or np.any(pixels < 0)
        or np.any(pixels >= [intrinsics.width, intrinsics.height])
        or np.any(turns <= 0)
    ):
        return PoseEstimate(status="unavailable", reason="invalid_opening")

    import cv2

    try:
        solutions = _ippe(objects, pixels, k)
    except cv2.error:
        solutions = []
    if not solutions:
        return PoseEstimate(status="unavailable", reason="solver_failed")

    valid = []
    for rvec, tvec in solutions:
        pose = _candidate(objects, pixels, k, rvec, tvec)
        if pose is not None:
            valid.append((pose, rvec, tvec))
    if not valid:
        return PoseEstimate(status="unavailable", reason="no_physical_solution")

    def ambiguous(candidates):
        if len(candidates) < 2:
            return False
        first, second = candidates
        return (
            second.reprojection_rmse_px <= _MAX_RMSE_PX
            and second.reprojection_rmse_px - first.reprojection_rmse_px <= _TIE_PX
            and math.dist(first.position_m, second.position_m) > _DISTINCT_POSITION_M
        )

    # Compare before local refinement, which can converge both seeds to one pose.
    initial = sorted(
        (item[0] for item in valid), key=lambda pose: pose.reprojection_rmse_px
    )
    if ambiguous(initial):
        return PoseEstimate(
            status="ambiguous", reason="competing_poses", alternatives=initial
        )

    # A slightly worse IPPE initialization can also converge to a second,
    # physically distinct local minimum with comparable pixel residuals.
    refined = []
    for pose, rvec, tvec in valid:
        try:
            rvec, tvec = cv2.solvePnPRefineLM(objects, pixels, k, None, rvec, tvec)
            improved = _candidate(objects, pixels, k, rvec, tvec)
            if improved and improved.reprojection_rmse_px < pose.reprojection_rmse_px:
                pose = improved
        except cv2.error:
            pass  # Keep the physically valid IPPE solution if refinement failed.
        refined.append(pose)
    refined.sort(key=lambda pose: pose.reprojection_rmse_px)
    if ambiguous(refined):
        return PoseEstimate(
            status="ambiguous", reason="competing_poses", alternatives=refined
        )
    best = refined[0]
    if best.reprojection_rmse_px > _MAX_RMSE_PX:
        return PoseEstimate(status="unavailable", reason="high_reprojection_error")
    return PoseEstimate(status="estimated", pose=best)
