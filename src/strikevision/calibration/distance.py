"""Recover the ground position of a ball known to be resting on the pitch."""

import math

import numpy as np

from ..schemas import (
    DistanceEstimate,
    EstimatedIntrinsics,
    Point,
    PoseEstimate,
    UnavailableIntrinsics,
)

BALL_DIAMETER_M = 0.22


def estimate_distance(
    center: Point | None,
    intrinsics: EstimatedIntrinsics | UnavailableIntrinsics | None,
    solution: PoseEstimate,
    *,
    ball_diameter_m: float = BALL_DIAMETER_M,
) -> DistanceEstimate:
    """Intersect an upright center ray with Y = radius, then measure in X,Z."""
    if not math.isfinite(ball_diameter_m) or ball_diameter_m <= 0:
        raise ValueError("Expected a positive finite ball diameter")
    if intrinsics is None or intrinsics.matrix is None:
        return DistanceEstimate(status="unavailable", reason="missing_intrinsics")
    if solution.status == "ambiguous":
        return DistanceEstimate(status="unavailable", reason="ambiguous_pose")
    pose = solution.pose
    if solution.status != "estimated" or pose is None:
        return DistanceEstimate(status="unavailable", reason="missing_pose")
    if center is None:
        return DistanceEstimate(status="unavailable", reason="no_stationary_ball")
    u, v = center
    if not (0 <= u < intrinsics.width and 0 <= v < intrinsics.height):
        return DistanceEstimate(status="unavailable", reason="invalid_center")

    camera = np.asarray(pose.position_m)
    # K maps upright camera rays to pixels. R.T undoes the rotation and
    # reversing the second component restores StrikeVision's upward Y.
    try:
        inverse = np.linalg.inv(intrinsics.matrix)
    except np.linalg.LinAlgError:
        return DistanceEstimate(status="unavailable", reason="invalid_geometry")
    rays = np.asarray(pose.rotation_cv).T @ inverse
    rays[1] *= -1
    if not (np.isfinite(rays).all() and np.isfinite(camera).all()):
        return DistanceEstimate(status="unavailable", reason="invalid_geometry")

    # A one-pixel displacement in any direction must not cross the horizon.
    ray = rays @ [u, v, 1]
    if abs(ray[1]) <= np.linalg.norm(rays[1, :2]):
        return DistanceEstimate(status="unavailable", reason="near_horizon")
    scale = (ball_diameter_m / 2 - camera[1]) / ray[1]
    if scale <= 0:
        return DistanceEstimate(status="unavailable", reason="behind_camera")
    x, _, z = camera + scale * ray
    if z >= 0:
        return DistanceEstimate(status="unavailable", reason="outside_field")

    # Local derivative of the ground point with respect to the image center.
    # Largest singular value = worst first-order shift per pixel at fixed pose.
    jacobian = scale * (rays[:, :2] - np.outer(ray, rays[1, :2] / ray[1]))
    if not (math.isfinite(math.hypot(x, z)) and np.isfinite(jacobian).all()):
        return DistanceEstimate(status="unavailable", reason="invalid_geometry")
    sensitivity = float(np.linalg.norm(jacobian[[0, 2]], ord=2))
    # Use the same uncertainty gate as the joint fit, here for a one-pixel
    # perturbation at fixed pose. This is not a full camera covariance.
    if sensitivity > max(1, 0.15 * math.hypot(x, z)) or -z <= 2 * np.linalg.norm(
        jacobian[2]
    ):
        return DistanceEstimate(
            status="unavailable",
            reason="high_uncertainty",
            pixel_sensitivity_m=sensitivity,
        )
    return DistanceEstimate(
        status="estimated",
        origin_m=(x, 0, z),
        distance_m=math.hypot(x, z),
        pixel_sensitivity_m=sensitivity,
    )
