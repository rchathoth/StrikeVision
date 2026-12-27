"""Local information and nonlinear sensitivity of fitted 3D paths."""

import math
from dataclasses import dataclass

import numpy as np

from ._flight_model import integrate, piecewise, weighted


def _jacobian(function, point):
    base = function(point)
    return np.stack(
        [(function(point + step) - base) / 1e-6 for step in 1e-6 * np.eye(len(point))],
        axis=-1,
    )


def _inverse(jac):
    if jac.shape[0] < jac.shape[1] or not np.isfinite(jac).all():
        raise np.linalg.LinAlgError("Underdetermined observations")
    u, s, vt = np.linalg.svd(jac, full_matrices=False)
    if s[-1] <= s[0] * 1e-9:
        raise np.linalg.LinAlgError
    return (vt.T / s) @ u.T


def joint_noise(joint, origin_m):
    """Factor joint covariance with a separate shared diameter-error column."""
    if joint is None:
        return None
    for placement in joint.shots:
        if placement.origin_m != tuple(origin_m) or placement.status != "estimated":
            continue
        if placement.calibration_covariance is None:
            return None
        covariance = np.asarray(placement.calibration_covariance)
        shared = np.asarray(placement.diameter_sensitivity or np.zeros(10))
        if (
            covariance.shape != (10, 10)
            or shared.shape != (10,)
            or not np.isfinite(shared).all()
            or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T)
        ):
            raise ValueError("Invalid calibration covariance")
        # A fixed focal term gives a legitimate null direction.
        values, vectors = np.linalg.eigh(covariance - np.outer(shared, shared))
        if values.min() < -np.finfo(float).eps * 10 * values.max():
            raise ValueError("Invalid calibration covariance")
        return np.column_stack((shared, vectors * np.sqrt(np.maximum(values, 0))))
    return None


@dataclass
class Uncertainty:
    axes: np.ndarray
    speed_std: float
    turn_std: float
    contact_error: float
    plane_bounds: np.ndarray | None = None
    hit_bounds: np.ndarray | None = None
    impulse_std: float | None = None
    outbound_z_std: float | None = None

    def supported(self, states):
        return (
            np.isfinite(self.axes).all()
            and np.max(np.linalg.norm(self.axes, axis=1)) <= 2.0
            and self.speed_std <= 0.15 * np.linalg.norm(states[0, 3:])
            and (
                self.hit_bounds is None
                or np.max(np.linalg.norm(self.hit_bounds, axis=1)) <= 2.0
            )
        )


def _sample_paths(
    shot, times, parameters, states, ground, noise, camera_noise, changes
):
    """Simulate nonlinear paths while preserving origin/launch correlations."""
    joint = np.vstack((noise, camera_noise[8:]))
    factor = np.linalg.cholesky(joint @ joint.T)
    rng = np.random.default_rng(913)
    draws = factor @ rng.standard_normal((len(joint), 1024))
    draws[:-2] += parameters[:, None]
    vx, vz, drag, turn, offset = draws[:5]
    valid = (
        (np.abs(vx) < 45)
        & (vz > 0.1)
        & (vz < 55)
        & (drag >= 0)
        & (drag < 0.06)
        & (np.abs(turn) < 1)
        & (offset >= shot.last_rest_s - shot.contact_s)
        & (offset < shot.first_motion_s - shot.contact_s)
    )
    if not ground:
        valid &= (draws[5] > 0) & (draws[5] < 40)
    previous = times[0]
    for change in changes:
        hit = draws[change.time_index]
        valid &= (hit > previous) & (hit < times[-1])
        if change.pitch:
            retention, restitution = draws[change.start : change.time_index]
            valid &= (
                (retention > 0.45)
                & (retention < 1)
                & (restitution > 0.2)
                & (restitution < 0.95)
            )
        previous = hit
    # Keep all feasible draws. Truncating to the first 128 makes the 95th
    # percentile depend on only about six observations in the tail.
    paths = draws[:, valid]
    if paths.shape[1] < 32:
        raise ValueError("Too few feasible launch perturbations")
    vx, vz, drag, turn, offset = paths[:5]
    initial = np.tile(states[0, :, None], (1, paths.shape[1]))
    initial[[0, 2]] += paths[-2:]
    initial[3], initial[5] = vx, vz
    if not ground:
        initial[4] = paths[5]
    origin = initial[:3].copy()
    first = integrate(initial, [1.0], drag, turn, ground, times[0] - offset)[0]
    motion = integrate(first, times - times[0], drag, turn, ground)
    impacts = []
    for change in changes:
        hit = paths[change.time_index]
        contact = integrate(initial, [1.0], drag, turn, ground, hit - offset)[0]
        impacts.append(contact[:3].copy())
        change.apply(contact, paths, origin[1])
        # Draws can straddle different measured timestamps. Group by bracket
        # instead of forcing all paths through the nominal contact interval.
        indices = np.searchsorted(times, hit)
        for index in np.unique(indices):
            ids = indices == index
            first_post = integrate(
                contact[:, ids],
                [1.0],
                drag[ids],
                turn[ids],
                ground,
                times[index] - hit[ids],
            )[0]
            motion[index:, :, ids] = integrate(
                first_post, times[index:] - times[index], drag[ids], turn[ids], ground
            )
        initial, offset = contact, hit
    return np.vstack((origin[None], motion[:, :3])), np.asarray(impacts)


def _plane_bounds(states, draws, sensitivity):
    """Intersect each supported path separately, preserving X,Y,Z correlations."""
    z = states[:, 2]
    indices = np.flatnonzero((z[:-1] < 0) & (z[1:] >= 0))
    if not len(indices):
        return None
    i = indices[0]
    step = states[i + 1, :3] - states[i, :3]
    t = -z[i] / step[2]
    xy = states[i, :2] + t * step[:2]
    # Implicit derivative of the location at Z = 0 (time moves with Z).
    error = (1 - t) * sensitivity[i, :3] + t * sensitivity[i + 1, :3]
    jac = error[:2] - step[:2, None] / step[2] * error[2]
    linear = 2 * np.linalg.norm(jac, axis=1)
    depth = draws[:, 2]
    passes = (depth[:-1] < 0) & (depth[1:] >= 0)
    b = np.flatnonzero(np.any(passes, axis=0))
    a = np.argmax(passes[:, b], axis=0)
    start = draws[a, :, b]
    delta = draws[a + 1, :, b] - start
    intersections = start[:, :2] - start[:, 2:] / delta[:, 2:] * delta[:, :2]
    # Retain failed intersections as worst-case draws in the same 95% bound.
    errors = np.full((draws.shape[-1], 2), np.inf)
    errors[b] = np.abs(intersections - xy)
    bound = np.quantile(errors, 0.95, axis=0, method="higher")
    return np.maximum(linear, bound) if np.isfinite(bound).all() else None


def propagate(
    scene,
    shot,
    calibration,
    origin_std,
    rows,
    fit,
    states,
    ground,
    changes=(),
):
    """Propagate shared calibration errors separately from frame-level noise."""
    pose = calibration.solution.pose
    corner_std = math.hypot(
        0.8, calibration.corner_jitter_px or 0, pose.reprojection_rmse_px
    )
    size = shot.setup.diameter_px if shot.setup else None

    def perturb(delta):
        pixels, sizes, _ = scene.project(states[:, :3], delta)
        # Goal corners and setup constrain a common camera and origin. Include
        # weak focal and lens priors consistent with stationary calibration.
        calibration_terms = np.r_[
            pixels[:4].ravel() / corner_std,
            pixels[4] / (0.65 if size else 1.5),
            sizes[0] / max(0.6, 0.025 * size) if size else [],
            # A focal length recovered from these same corners contributes
            # no independent lens information.
            []
            if calibration.intrinsics.method == "goal_geometry"
            else [delta[6] / 0.06],
            delta[7] / 0.04,
            delta[8:] / origin_std if origin_std else [],
        ]
        # The ground-height constraint is independent of camera parameters.
        return np.r_[
            calibration_terms,
            weighted(rows, pixels[5:], sizes[1:]),
            [0 for change in changes if change.pitch],
        ]

    camera_jac = _jacobian(perturb, np.zeros(10))
    calibration_jac, measurement_jac = np.split(camera_jac, [-len(fit.fun)])
    camera_noise = scene.camera_noise
    if camera_noise is None:
        independent = _inverse(calibration_jac)
        shared = np.zeros(10)
        if size:
            shared = independent[:, 10] * (0.025 * size / max(0.6, 0.025 * size))
        camera_noise = np.column_stack((shared, independent))
    # Implicit differentiation of least squares. The fit responds to camera
    # perturbations as well as to independent errors in each measurement.
    reduced = fit.fun @ fit.fun / (len(fit.fun) - len(fit.x))
    # Match SciPy's soft-L1 Jacobian scaling for the camera perturbations.
    measurement_jac *= (1 + (fit.fun[:, None] / 2) ** 2) ** -0.75
    common = measurement_jac @ camera_noise
    # All measured silhouettes share the same 2.5% scale sensitivity as setup.
    # Keep it correlated instead of inflating the diagonal for each frame.
    sized = rows[rows[:, 3] > 0]
    section = slice(2 * len(rows), 2 * len(rows) + len(sized))
    common[section, 0] -= (
        0.025 * sized[:, 3] / sized[:, 5] * (1 + (fit.fun[section] / 2) ** 2) ** -0.75
    )
    # Joint local information from the calibration prior and measured flight.
    # Only directions distinguishable from launch perturbations in the image
    # can tighten the prior. The global camera estimate itself stays fixed.
    n, q = len(fit.x), common.shape[1]
    scale = math.sqrt(max(1, reduced))
    jac = np.block(
        [
            [fit.jac / scale, common / scale],
            [np.zeros((q, n)), np.eye(q)],
        ]
    )
    response = _inverse(jac)
    noise = response[:n]
    camera_noise = camera_noise @ response[n:]

    def predict(p):
        motion, incoming = piecewise(p, rows[:, 0], scene.origin, ground, changes)
        return np.vstack((motion, incoming)) if changes else motion

    sensitivity = _jacobian(predict, fit.x) @ noise
    sensitivity[:, 0] += camera_noise[8]
    sensitivity[:, 2] += camera_noise[9]
    draws, impacts = _sample_paths(
        shot, rows[:, 0], fit.x, states, ground, noise, camera_noise, changes
    )
    sampled = np.quantile(np.abs(draws - states[:, :3, None]), 0.95, axis=2)
    linear = 2 * np.linalg.norm(sensitivity[: len(states), :3], axis=2)
    contact_error = min(
        2 * np.linalg.norm(noise[4]),
        max(
            shot.first_motion_s - shot.contact_s - fit.x[4],
            fit.x[4] + shot.contact_s - shot.last_rest_s,
        ),
    )
    bounds = Uncertainty(
        np.maximum(linear, sampled),
        np.linalg.norm(sensitivity[0, 3:]),
        np.linalg.norm(noise[3]),
        contact_error,
    )
    if changes:
        incoming = predict(fit.x)[len(states) :, :3]
        sampled_hit = np.quantile(np.abs(impacts - incoming[:, :, None]), 0.95, axis=2)
        bounds.hit_bounds = np.maximum(
            2 * np.linalg.norm(sensitivity[len(states) :, :3], axis=2), sampled_hit
        )
        split = np.searchsorted(rows[:, 0], fit.x[-1])
        bounds.impulse_std = np.linalg.norm(
            sensitivity[split + 1, 3:] - sensitivity[-1, 3:]
        )
        bounds.outbound_z_std = np.linalg.norm(sensitivity[split + 1, 5])
    else:
        bounds.plane_bounds = _plane_bounds(states, draws, sensitivity)
    return bounds
