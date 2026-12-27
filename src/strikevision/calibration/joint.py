"""Joint stationary-camera and resting-sphere bundle adjustment in upright pixels."""

import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..schemas import (
    CalibrationReport,
    CameraPose,
    DistanceEstimate,
    EstimatedIntrinsics,
    JointCalibration,
    StationaryBall,
)
from .distance import BALL_DIAMETER_M
from .intrinsics import _goal_seed
from .pose import goal_points

# Provisional noise floors. Repeated frames share segmentation and lens errors.
_CORNER_PX = 0.8
_CENTER_PX = 0.65
_SCALE_STD = 0.06
_K1_STD = 0.04
_FLIP = np.array([1, -1, 1])


def _project(camera, focal, principal, k1, radius):
    """Pinhole corners and area-equivalent diameters of sphere silhouettes."""
    xy, z = camera[:, :2], camera[:, 2]
    depth = np.maximum(z, radius + 1e-5)
    uv = xy / depth[:, None]
    # The center of the perspective ellipse differs from the projection
    # of the sphere center. Its semiaxes differ for off-axis observations.
    denom = depth[4:] ** 2 - radius**2
    uv[4:] *= (depth[4:] ** 2 / denom)[:, None]
    obliquity = 1 + (xy[4:] ** 2).sum(axis=1) / denom
    diameter = 2 * radius * obliquity**0.25 * np.sqrt(np.prod(focal) / denom)
    # First-order change in area over a small silhouette under radial distortion.
    radial = k1 * (uv**2).sum(axis=1)
    area_scale = (1 + radial[4:]) * (1 + 3 * radial[4:])
    pixels = principal + focal * uv * (1 + radial[:, None])
    return pixels, diameter * np.sqrt(np.maximum(0, area_scale))


def _unknown_camera(report):
    """Initialize a free focal fit without relying on lens metadata or OpenCV."""
    width, height = report.image_size
    aspect = report.pixel_aspect_ratio
    _, _, rotation, translation, fy = _goal_seed(
        report.opening, width, height, report.goal_width_m, report.goal_height_m, aspect
    )
    center = -rotation.inv().apply(translation) * _FLIP
    matrix = rotation.as_matrix()
    seed = CameraPose(
        position_m=center,
        rotation_cv=matrix,
        translation_cv_m=translation,
        forward=matrix[2] * _FLIP,
        reprojection_rmse_px=0,
    )
    k = EstimatedIntrinsics(
        width=width,
        height=height,
        method="goal_geometry",
        matrix=((fy / aspect, 0, width / 2), (0, fy, height / 2), (0, 0, 1)),
    )
    return report.model_copy(update={"intrinsics": k}), [seed]


def _fit(seed, report, balls, radius, fix_focal):
    free = report.intrinsics.method == "goal_geometry"
    k = np.array(report.intrinsics.matrix)
    focal, principal = k.diagonal()[:2], k[:2, 2]
    corners = goal_points(report.goal_width_m, report.goal_height_m)
    centers = np.array([b.center for b in balls])
    observed = np.vstack((report.opening.polygon(), centers))
    sizes = np.array([b.diameter_px or 0 for b in balls])
    measured = sizes > 0
    size_std = np.maximum(0.6, 0.025 * sizes)
    center_std = np.where(measured, _CENTER_PX, 1.5)
    corner_std = math.hypot(_CORNER_PX, report.corner_jitter_px or 0)
    rotation = Rotation.from_matrix(seed.rotation_cv)
    # Initialize each X,Z with a ground intersection. Diameter also provides
    # an initial depth for a seed whose horizon is on the wrong side.
    rays = np.column_stack(((centers - principal) / focal, np.ones(len(balls))))
    world = rotation.inv().apply(rays) * _FLIP
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = (radius - seed.position_m[1]) / world[:, 1]
        approx = 2 * radius * np.sqrt(np.prod(focal)) / sizes
    depth = np.where(measured, approx, depth)
    if not np.all(np.isfinite(depth) & (depth > radius)):
        return None
    xz = (seed.position_m + depth[:, None] * world)[:, [0, 2]]
    xz[:, 1] = np.minimum(-0.01, xz[:, 1])
    initial = np.r_[seed.position_m, rotation.as_rotvec(), 1.0, 0.0, xz.ravel()]
    lower, upper = np.full_like(initial, -np.inf), np.full_like(initial, np.inf)
    lower[1], upper[2], upper[9::2] = 0, 0, 0
    lower[6:8], upper[6:8] = [0.8, -0.15], [1.25, 0.15]

    if free:
        lower[6], upper[6] = 0, np.inf

    # Remove the focal parameter and its prior together. Keep the projection
    # layout identical for the two models.
    if fix_focal:
        initial, lower, upper = (np.delete(a, 6) for a in (initial, lower, upper))

    def expand(p):
        return np.insert(p, 6, 1.0) if fix_focal else p

    def predict(p):
        xyz = np.column_stack((p[8::2], np.full(len(balls), radius), p[9::2]))
        rotation = Rotation.from_rotvec(p[3:6])
        camera = rotation.apply((np.vstack((corners, xyz)) - p[:3]) * _FLIP)
        pixels, diameters = _project(camera, focal * p[6], principal, p[7], radius)
        return pixels - observed, diameters - sizes, camera

    def residuals(p):
        p = expand(p)
        delta, ds, _ = predict(p)
        return np.r_[
            (delta[:4] / corner_std).ravel(),
            (delta[4:] / center_std[:, None]).ravel(),
            ds[measured] / size_std[measured],
            [] if fix_focal or free else [(p[6] - 1) / _SCALE_STD],
            p[7] / _K1_STD,
        ]

    fit = least_squares(
        residuals, initial, bounds=(lower, upper), x_scale="jac", max_nfev=150
    )
    p = expand(fit.x)
    delta, ds, camera = predict(p)
    rmse = np.sqrt(np.mean((delta[:4] ** 2).sum(axis=1)))
    # No extrapolation through a folding radial map, behind the camera,
    # outside the field or against a parameter bound.
    r2 = ((camera[:, :2] / np.maximum(camera[:, 2:], radius)) ** 2).sum(axis=1)
    if (
        not fit.success
        or fit.active_mask.any()
        or p[1] <= radius
        or np.min(camera[:, 2]) <= radius
        or np.min(1 + 3 * p[7] * r2) <= 0
        or rmse > 3
        or np.max(np.abs(fit.fun)) > 3.5
    ):
        return None

    rot = Rotation.from_rotvec(p[3:6]).as_matrix()
    pose = CameraPose(
        position_m=p[:3],
        rotation_cv=rot,
        translation_cv_m=-rot @ (p[:3] * _FLIP),
        forward=rot[2] * _FLIP,
        reprojection_rmse_px=rmse,
    )
    k[0, 0] *= p[6]
    k[1, 1] *= p[6]
    refined = EstimatedIntrinsics(
        width=report.intrinsics.width,
        height=report.intrinsics.height,
        matrix=k,
        method="joint",
    )
    return fit, pose, refined, [float(v) if ok else None for v, ok in zip(ds, measured)]


def _uncertainty(fit, balls):
    # Local covariance for the complete fit, including any lens priors.
    # Never let small residuals shrink the assumed noise floors.
    u, values, vt = np.linalg.svd(fit.jac, full_matrices=False)
    if values[-1] <= values[0] * 1e-10:
        return None
    reduced = 2 * fit.cost / (len(fit.fun) - len(fit.x))
    covariance = (vt.T / values**2) @ vt * max(1, reduced)
    # The same ball is reused. A common diameter-scale error cannot average
    # away across placements. Propagate the shared 2.5% scale perturbation
    # through the entire fit in addition to independent boundary noise.
    sizes = np.array([b.diameter_px for b in balls if b.diameter_px])
    perturbation = np.zeros_like(fit.fun)
    begin = 8 + 2 * len(balls)
    perturbation[begin : begin + len(sizes)] = (
        0.025 * sizes / np.maximum(0.6, 0.025 * sizes)
    )
    response = (vt.T / values) @ (u.T @ perturbation)
    covariance += np.outer(response, response)
    std = np.sqrt(np.diag(covariance))
    return covariance, std, response, reduced


def _conflicts_with_metadata(free, balls):
    # The likelihood can be asymmetric in focal length. Even if the cost
    # difference is marginal, a tag outside the combined two-sigma interval
    # should not supply the scale of an otherwise weakly constrained fit.
    uncertainty = _uncertainty(free, balls)
    if uncertainty is None:
        return False
    _, std, _, _ = uncertainty
    return abs(free.x[6] - 1) > 2 * math.hypot(std[6], _SCALE_STD)


def joint_calibration(
    report: CalibrationReport,
    balls: list[StationaryBall],
    *,
    ball_diameter_m: float = BALL_DIAMETER_M,
    fix_focal: bool = False,
) -> JointCalibration:
    """Refine one shared camera and one X,Z per distinct placement.

    The goal-only report stays intact. Only independent boundary measurements
    constrain size. Center-only placements can benefit from other placements.
    """
    return _solve(
        report,
        balls,
        ball_diameter_m=ball_diameter_m,
        fix_focal=fix_focal,
        allow_rejection=True,
    )


def _solve(report, balls, *, ball_diameter_m, fix_focal, allow_rejection):
    if not math.isfinite(ball_diameter_m) or ball_diameter_m <= 0:
        raise ValueError("Expected a positive finite ball diameter")
    result = JointCalibration(status="unavailable", observations=balls)
    solution = report.solution
    seeds = [solution.pose] if solution.pose else solution.alternatives
    k = report.intrinsics
    if (
        report.opening is None
        or report.image_size is None
        or report.goal_status != "candidate"
    ):
        result.reason = "missing_calibration"
        return result
    if not seeds or k.matrix is None:
        if fix_focal or (
            k.matrix is None
            and k.reason not in ("missing_35mm_equivalent", "invalid_focal_length")
        ):
            result.reason = "missing_calibration"
            return result
        try:
            report, seeds = _unknown_camera(report)
            k = report.intrinsics
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            result.reason = "inconsistent_geometry"
            return result
    if fix_focal and k.method == "goal_geometry":
        result.reason = "missing_calibration"
        return result
    if not balls:
        result.reason = "no_stationary_ball"
        return result
    if not any(b.diameter_px for b in balls):
        result.reason = "no_reliable_diameter"
        return result
    for b in balls:
        u, v = b.center
        r = (b.diameter_px or 0) / 2
        if not (r <= u < k.width - r and r <= v < k.height - r):
            result.reason = "invalid_observation"
            return result

    def alternatives(model):
        rows = []
        for seed in seeds:
            try:
                candidate = _fit(seed, model, balls, ball_diameter_m / 2, fix_focal)
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                continue
            if candidate is not None:
                rows.append(candidate)
        return sorted(rows, key=lambda row: row[0].cost)

    candidates = alternatives(report)
    if (
        not fix_focal
        and k.method == "35mm_equivalent_diagonal"
        and (not candidates or candidates[0][0].cost > 2)
    ):
        # A lens tag can predate an export crop. Check the same seeds without
        # its scale prior. Require a decisive improvement and a constrained
        # free focal (checked against the final covariance below).
        independent = k.model_copy(update={"method": "goal_geometry"})
        free = alternatives(report.model_copy(update={"intrinsics": independent}))
        if free and (
            not candidates
            or candidates[0][0].cost - free[0][0].cost > 2
            or _conflicts_with_metadata(free[0][0], balls)
        ):
            candidates, k = free, independent
    if not candidates:
        # With at least three independent size constraints left, retry dropping
        # one placement. Only a unique deletion can identify the faulty input.
        if allow_rejection and sum(b.diameter_px is not None for b in balls) >= 4:
            accepted = []
            for i in range(len(balls)):
                subset = balls[:i] + balls[i + 1 :]
                trial = _solve(
                    report,
                    subset,
                    ball_diameter_m=ball_diameter_m,
                    fix_focal=fix_focal,
                    allow_rejection=False,
                )
                if trial.status == "estimated":
                    accepted.append((i, trial))
                    if len(accepted) > 1:
                        break
            if len(accepted) == 1:
                i, trial = accepted[0]
                trial.observations = balls
                trial.rejected_observations = [i]
                trial.shots.insert(
                    i, DistanceEstimate(status="unavailable", reason="joint_fit_failed")
                )
                trial.diameter_residuals_px.insert(i, None)
                return trial
        result.reason = "inconsistent_geometry"
        return result
    fit, pose, refined, residuals = candidates[0]
    start = 7 if fix_focal else 8
    for other, alternative, _, _ in candidates[1:]:
        if other.cost - fit.cost < 2 and (
            math.dist(pose.position_m, alternative.position_m) > 0.1
            or np.max(np.abs(fit.x[start:] - other.x[start:])) > 0.1
        ):
            result.status, result.reason = "ambiguous", "competing_poses"
            return result

    uncertainty = _uncertainty(fit, balls)
    if uncertainty is None:
        result.reason = "ill_conditioned"
        return result
    covariance, std, response, reduced = uncertainty
    if not fix_focal and k.method == "goal_geometry" and std[6] > 0.15 * fit.x[6]:
        result.reason = "ill_conditioned"
        return result
    result.status = "estimated"
    result.pose, result.intrinsics = pose, refined
    result.radial_k1 = fit.x[start - 1]
    result.radial_k1_std = std[start - 1]
    result.focal_scale_std = 0.0 if fix_focal else std[6] / fit.x[6]
    result.camera_position_std_m = tuple(std[:3])
    result.diameter_residuals_px = residuals
    deviations = []
    for i in range(start, len(fit.x), 2):
        xz = fit.x[i : i + 2]
        distance = np.linalg.norm(xz)
        gradient = xz / distance
        sigma = float(np.sqrt(gradient @ covariance[i : i + 2, i : i + 2] @ gradient))
        deviations.append(sigma)
        if sigma > max(1, 0.15 * distance) or -xz[1] <= 2 * std[i + 1]:
            shot = DistanceEstimate(
                status="unavailable", reason="high_uncertainty", distance_std_m=sigma
            )
        else:
            indices = [*range(start), i, i + 1]
            block = covariance[np.ix_(indices, indices)]
            shared = response[indices]
            if fix_focal:
                shared = np.insert(shared, 6, 0)
                block = np.insert(np.insert(block, 6, 0, axis=0), 6, 0, axis=1)
            else:
                # Relative focal perturbation is with respect to the fitted K.
                shared[6] /= fit.x[6]
                block[:, 6] /= fit.x[6]
                block[6, :] /= fit.x[6]
            shot = DistanceEstimate(
                status="estimated",
                calibration_covariance=block.tolist(),
                diameter_sensitivity=shared.tolist(),
                origin_m=(xz[0], 0, xz[1]),
                distance_m=distance,
                distance_std_m=sigma,
            )
        result.shots.append(shot)
    # Heuristic quality score, not an empirical probability of correctness.
    result.confidence = 1 / (1 + (max(deviations) / 0.5) ** 2 + max(0, reduced - 1))
    return result
