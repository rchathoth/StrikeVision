"""Supported shot motion in goal-relative metres and decoded seconds."""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .calibration.distance import BALL_DIAMETER_M
from .calibration.joint import _project
from .calibration.pose import goal_points
from .schemas import CalibrationReport, MatrixRow, ShotEvent

# Provisional evidence requirements. A short occlusion does not create samples.
_MAX_GAP_S = 0.08
_MIN_SAMPLES = 6
_MIN_SPAN_S = 0.15
_GRAVITY = 9.81


class FlightSample(BaseModel):
    timestamp_s: float
    position_m: MatrixRow
    velocity_mps: MatrixRow
    uncertainty_m: float
    axis_uncertainty_m: MatrixRow | None = None


class Trajectory(BaseModel):
    status: Literal["estimated", "unavailable"]
    reason: str | None = None
    model: Literal["airborne", "ground"] | None = None
    end_reason: Literal["last_observation", "gap", "impact"] | None = None
    samples: list[FlightSample] = Field(default_factory=list)
    reprojection_rmse_px: float | None = None
    diameter_count: int = 0
    speed_std_mps: float | None = None
    lateral_acceleration_mps2: float | None = None
    drag_per_m: float | None = None
    bounce_s: float | None = None


@dataclass
class _Scene:
    origin: np.ndarray
    radius: float
    corners: np.ndarray
    camera: np.ndarray
    axes: np.ndarray
    focal: np.ndarray
    principal: np.ndarray
    k1: float

    def project(self, positions, delta=None):
        # Perturbations for calibration sensitivity: camera translation and
        # rotation, fractional focal length, k1 and ground origin in X,Z.
        if delta is None:
            delta = np.zeros(10)
        world = np.vstack((self.corners, positions + [delta[8], 0, delta[9]]))
        axes = self.axes
        if np.any(delta[3:6]):
            axes = Rotation.from_rotvec(delta[3:6]).as_matrix() @ axes
        camera = (world - self.camera - delta[:3]) @ axes.T
        pixels, sizes = _project(
            camera,
            self.focal * (1 + delta[6]),
            self.principal,
            self.k1 + delta[7],
            self.radius,
        )
        return pixels, sizes, camera[4:]


def _measurements(shot, intrinsics):
    rows = []
    previous = shot.contact_s
    for row in shot.observations:
        point, t = row.point, row.timestamp_s
        ball = point.observation
        if (
            row.flags
            or row.track_id != shot.track_id
            or t is None
            or not 0 < t - previous <= _MAX_GAP_S
            or (row.width, row.height) != (intrinsics.width, intrinsics.height)
        ):
            break
        if (
            not ball
            or point.source not in ("full", "crop")
            or ball.measurement == "clipped"
        ):
            continue
        u, v = ball.center
        if not (0 <= u < row.width and 0 <= v < row.height):
            break
        size = ball.diameter_px if ball.measurement in ("circle", "ellipse") else None
        quality = math.sqrt(max(0.1, ball.confidence))
        rows.append(
            (
                t,
                u,
                v,
                size or 0,
                (0.65 if size else 1.5) / quality,
                max(0.6, 0.03 * (size or 0)) / quality,
                row.frame_index,
            )
        )
        previous = t
    return np.array(rows)


def _integrate(initial, times, drag, turn, ground, time_scale=1.0):
    """Integrate one or many paths with quadratic drag and a horizontal turn."""
    gravity = 0 if ground else _GRAVITY

    def rhs(_, state):
        x, y, z = state.reshape(initial.shape)[3:]
        resistance = drag * np.sqrt(x * x + y * y + z * z)
        derivative = np.array(
            [
                x,
                y,
                z,
                turn * z - resistance * x,
                -gravity - resistance * y,
                -turn * x - resistance * z,
            ]
        )
        return (derivative * time_scale).ravel()

    result = solve_ivp(
        rhs, (0, times[-1]), initial.ravel(), t_eval=times, rtol=1e-7, atol=1e-8
    )
    if not result.success:
        raise ValueError("integration failed")
    return result.y.T.reshape(-1, *initial.shape)


def _states(parameters, times, origin, ground):
    vx, vz, drag, turn, offset, *vertical = parameters
    initial = np.array([*origin, vx, 0 if ground else vertical[0], vz])
    return np.vstack((initial, _integrate(initial, times - offset, drag, turn, ground)))


def _bounced(parameters, times, origin, split):
    """One contact at pitch height. Samples remain at measured timestamps."""
    retention, restitution, hit = parameters[6:]
    pre = _states(parameters[:6], np.r_[times[:split], hit], origin, False)
    contact = pre[-1].copy()
    height_error = contact[1] - origin[1]
    contact[1] = origin[1]
    contact[3:] *= [retention, -restitution, retention]
    post = _integrate(contact, times[split:] - hit, *parameters[2:4], False)
    return np.vstack((pre[:-1], post)), height_error


def _weighted(rows, pixels, sizes):
    sized = rows[:, 3] > 0
    return np.r_[
        ((pixels - rows[:, 1:3]) / rows[:, 4:5]).ravel(),
        ((sizes - rows[:, 3]) / rows[:, 5])[sized],
    ]


def _bounds(bracket, ground):
    low = [-45, 0.1, 0, -1, bracket[0]]
    high = [45, 55, 0.06, 1, bracket[1]]
    if not ground:
        low.append(0)
        high.append(40)
    return low, high


def _fit(scene, rows, bracket, ground):
    # Linear launch seed: the two perspective equations per ray, initially
    # ignoring drag, radial distortion and the small sphere-center correction.
    times = rows[:, 0]
    rays = (rows[:, 1:3] - scene.principal) / scene.focal
    equations = scene.axes[:2] - rays[:, :, None] * scene.axes[2]
    base = np.tile(scene.origin - scene.camera, (len(rows), 1))
    if not ground:
        base[:, 1] -= 0.5 * _GRAVITY * times**2
    lhs = (equations * times[:, None, None]).reshape(-1, 3)
    rhs = -(equations * base[:, None, :]).sum(axis=2).ravel()
    vx, vy, vz = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    low, high = _bounds(bracket, ground)
    initial = [vx, vz, 0.01, 0, 0]
    if not ground:
        initial.append(vy)

    def residual(p):
        xyz = _states(p, times, scene.origin, ground)[1:, :3]
        pixels, sizes, _ = scene.project(xyz)
        return _weighted(rows, pixels[4:], sizes)

    fit = least_squares(
        residual,
        np.clip(initial, low, high),
        bounds=(low, high),
        loss="soft_l1",
        f_scale=2,
        x_scale="jac",
        max_nfev=50,
    )
    states = _states(fit.x, times, scene.origin, ground)
    return _checked_fit(scene, rows, fit, states, ground)


def _checked_fit(scene, rows, fit, states, ground):
    pixels, _, camera = scene.project(states[1:, :3])
    rmse = np.sqrt(np.mean(np.sum((pixels[4:] - rows[:, 1:3]) ** 2, axis=1)))
    errors = fit.fun[: 2 * len(rows)].reshape(-1, 2)
    if (
        not fit.success
        or np.any(fit.active_mask[[0, 1, 3]])
        or fit.active_mask[2] > 0
        or np.min(camera[:, 2]) <= scene.radius
        or np.any(
            1 + 3 * scene.k1 * ((camera[:, :2] / camera[:, 2:]) ** 2).sum(axis=1) <= 0
        )
        or np.min(states[:, 1]) < scene.radius - 0.01
        or not 3 <= np.linalg.norm(states[0, 3:]) <= 55
        or np.max(np.abs(fit.fun)) > 5
        or np.max(np.abs(errors[-1])) > 3
        or np.mean(fit.fun**2) > 3
    ):
        return None
    return fit, states, rmse, ground


def _try_bounce(scene, data, bracket, fit, states, axes, shot, calibration, origin_std):
    """Consider only a resolved ground contact ahead of the goal frame."""
    split = len(states) - 1
    if states[-1, 1] < scene.radius:
        split -= 1
    post = data[split:]
    adjacent = data[split - 2 : split + 2]
    a, b = data[split - 1 : split + 1, 0]
    if (
        split < _MIN_SAMPLES
        or len(post) < _MIN_SAMPLES
        or post[-1, 0] - b < _MIN_SPAN_S
        or np.count_nonzero(post[:, 3]) < _MIN_SAMPLES
        or np.any(np.diff(adjacent[:, 0]) > 0.035)
        or np.any(np.diff(adjacent[:, 6]) != 1)
        or not np.any(adjacent[:2, 3])
        or not np.any(adjacent[2:, 3])
        or states[split, 4] > -1
        or states[split, 1] - scene.radius > 0.15
        or states[split, 2] + axes[split, 2] >= -scene.radius
    ):
        return None
    # Refit both arcs with a shared location, drag and turn. A pitch
    # bounce may dissipate speed but cannot reverse horizontal direction.
    low, high = _bounds(bracket, False)
    low += [0.45, 0.2, a + 2e-6]
    high += [1.0, 0.95, b - 2e-6]

    def residual(p):
        positions, height = _bounced(p, data[:, 0], scene.origin, split)
        pixels, sizes, _ = scene.project(positions[1:, :3])
        return np.r_[_weighted(data, pixels[4:], sizes), height / 0.001]

    joint = least_squares(
        residual,
        np.r_[fit.x, 0.8, 0.65, (a + b) / 2],
        bounds=(low, high),
        loss="soft_l1",
        f_scale=2,
        x_scale="jac",
        max_nfev=50,
    )
    motion, height = _bounced(joint.x, data[:, 0], scene.origin, split)
    checked = _checked_fit(scene, data, joint, motion, False)
    if (
        np.any(joint.active_mask[6:])
        or abs(height) > 0.002
        or motion[split, 4] > -1
        or motion[split + 1, 4] < 0.6
        or np.any(motion[:, 5] <= 0)
        or np.any(
            np.abs(motion[: split + 1, :3] - states[: split + 1, :3])
            > axes[: split + 1]
        )
        or not checked
    ):
        return None
    bounds, speed, _ = _uncertainty(
        scene, shot, calibration, origin_std, data, joint, motion, False, split
    )
    post = motion[split + 1 :]
    spread = np.linalg.norm(bounds, axis=1)
    if (
        np.max(spread) <= 2.0
        and speed <= 0.15 * np.linalg.norm(motion[0, 3:])
        and post[0, 2] + bounds[split + 1, 2] < -scene.radius
        and np.max(post[:, 1] - bounds[split + 1 :, 1]) > scene.radius + 0.03
    ):
        return joint, motion, checked[2], bounds, spread, speed
    return None


def _segment(scene, data, bracket):
    """Keep only a prefix consistent with one motion model, before any impact."""
    minimum = max(_MIN_SAMPLES, np.searchsorted(data[:, 0], _MIN_SPAN_S - 1e-9) + 1)

    def attempt(n):
        rows = data[:n]
        fit = _fit(scene, rows, bracket, False)
        if fit is None:
            fit = _fit(scene, rows, bracket, True)
        return fit

    if minimum > len(data):
        return None
    fit = attempt(len(data))
    if fit:
        return fit
    # A long rebound or rolling tail can dominate a full-track robust loss.
    # Search for the last supported measurement, never extrapolate to impact.
    best = None
    left, right = minimum, len(data) - 1
    while left <= right:
        mid = (left + right) // 2
        fit = attempt(mid)
        if fit is None:
            right = mid - 1
        else:
            best = fit
            left = mid + 1
    return best


def _jacobian(function, point):
    base = function(point)
    return np.stack(
        [(function(point + step) - base) / 1e-6 for step in 1e-6 * np.eye(len(point))],
        axis=-1,
    )


def _inverse(jac):
    u, s, vt = np.linalg.svd(jac, full_matrices=False)
    if s[-1] <= s[0] * 1e-9:
        raise np.linalg.LinAlgError
    return (vt.T / s) @ u.T


def _sample_paths(shot, times, parameters, states, ground, noise, camera_noise, split):
    """Check the linear bounds with nonlinear paths from local Gaussian draws."""
    # The same camera error perturbs both launch and metric origin. Compress
    # the full joint noise map before sampling, preserving those correlations.
    joint = np.zeros((len(parameters) + 2, noise.shape[1]))
    joint[:-2] = noise
    joint[-2:, : camera_noise.shape[1]] = camera_noise[8:]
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
    if split:
        retention, restitution, hit = draws[6:9]
        valid &= (
            (retention > 0.45)
            & (retention < 1)
            & (restitution > 0.2)
            & (restitution < 0.95)
            & (hit > times[split - 1])
            & (hit < times[split])
        )
    paths = draws[:, valid][:, :128]
    if paths.shape[1] < 32:
        raise ValueError("Too few feasible launch perturbations")
    vx, vz, drag, turn, offset = paths[:5]
    initial = np.tile(states[0, :, None], (1, paths.shape[1]))
    initial[[0, 2]] += paths[-2:]
    initial[3], initial[5] = vx, vz
    if not ground:
        initial[4] = paths[5]
    # Scale integration time per draw up to the first measured timestamp.
    # All paths then share the actual observation times, including short gaps.
    first = _integrate(initial, [1.0], drag, turn, ground, times[0] - offset)[0]
    motion = _integrate(first, times[:split] - times[0], drag, turn, ground)
    if split:
        retention, restitution, hit = paths[6:9]
        contact = _integrate(
            motion[-1], [1.0], drag, turn, False, hit - times[split - 1]
        )[0]
        contact[1] = initial[1]
        contact[3:] *= np.array([retention, -restitution, retention])
        first_post = _integrate(contact, [1.0], drag, turn, False, times[split] - hit)[
            0
        ]
        post = _integrate(first_post, times[split:] - times[split], drag, turn, False)
        motion = np.vstack((motion, post))
    positions = np.vstack((initial[None, :3], motion[:, :3]))
    return np.quantile(np.abs(positions - states[:, :3, None]), 0.95, axis=2)


def _uncertainty(
    scene, shot, calibration, origin_std, rows, fit, states, ground, split=None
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
            delta[6] / 0.06,
            delta[7] / 0.04,
            delta[8:] / origin_std if origin_std else [],
        ]
        # The ground-height constraint is independent of camera parameters.
        return np.r_[
            calibration_terms,
            _weighted(rows, pixels[5:], sizes[1:]),
            [0] if split else [],
        ]

    camera_jac = _jacobian(perturb, np.zeros(10))
    calibration_jac, measurement_jac = np.split(camera_jac, [-len(fit.fun)])
    camera_noise = _inverse(calibration_jac)
    # Implicit differentiation of least squares. The fit responds to camera
    # perturbations as well as to independent errors in each measurement.
    reduced = fit.fun @ fit.fun / (len(fit.fun) - len(fit.x))
    local = _inverse(fit.jac)
    # Match SciPy's soft-L1 Jacobian scaling for the camera perturbations.
    measurement_jac *= (1 + (fit.fun[:, None] / 2) ** 2) ** -0.75
    noise = np.hstack(
        (-local @ measurement_jac @ camera_noise, local * math.sqrt(max(1, reduced)))
    )

    def predict(p):
        if split:
            return _bounced(p, rows[:, 0], scene.origin, split)[0]
        return _states(p, rows[:, 0], scene.origin, ground)

    state_jac = _jacobian(predict, fit.x)
    sensitivity = state_jac @ noise
    sensitivity[:, 0, : camera_noise.shape[1]] += camera_noise[8]
    sensitivity[:, 2, : camera_noise.shape[1]] += camera_noise[9]
    # Keep the local two-sigma scale as a floor for the simulated bounds.
    radius = 2 * np.linalg.norm(sensitivity[:, :3], axis=2)
    sampled = _sample_paths(
        shot, rows[:, 0], fit.x, states, ground, noise, camera_noise, split
    )
    speed_std = np.linalg.norm(sensitivity[0, 3:])
    turn_std = np.linalg.norm(noise[3])
    return np.maximum(radius, sampled), speed_std, turn_std


def reconstruct(
    shot: ShotEvent,
    calibration: CalibrationReport,
    origin_m: MatrixRow,
    *,
    ball_diameter_m: float = BALL_DIAMETER_M,
    radial_k1: float = 0.0,
    origin_std_m: float = 0.0,
) -> Trajectory:
    """Fit from a ground origin. The first sample refines the contact bracket."""
    if not math.isfinite(ball_diameter_m) or ball_diameter_m <= 0:
        raise ValueError("Expected a positive finite ball diameter")
    if not math.isfinite(origin_std_m) or origin_std_m < 0:
        raise ValueError("Expected finite nonnegative origin uncertainty")

    def unavailable(reason):
        return Trajectory(status="unavailable", reason=reason)

    intrinsics = calibration.intrinsics
    pose = calibration.solution.pose
    if (
        calibration.goal_status != "candidate"
        or calibration.solution.status != "estimated"
        or not pose
        or not intrinsics.matrix
    ):
        return unavailable("missing_calibration")
    radius = ball_diameter_m / 2
    k = np.asarray(intrinsics.matrix)
    scene = _Scene(
        np.array([origin_m[0], radius, origin_m[2]]),
        radius,
        goal_points(calibration.goal_width_m, calibration.goal_height_m),
        np.array(pose.position_m),
        np.asarray(pose.rotation_cv) * [1, -1, 1],
        k.diagonal()[:2],
        k[:2, 2],
        radial_k1,
    )
    if (
        not np.isfinite([*origin_m, *k.ravel(), radial_k1]).all()
        or np.min(scene.focal) <= 0
        or origin_m[2] >= 0
        or (scene.axes @ (scene.origin - scene.camera))[2] <= radius
    ):
        return unavailable("invalid_geometry")
    pixels, _, _ = scene.project(scene.origin)
    if not math.dist(pixels[-1], shot.origin_px) <= 5:
        return unavailable("inconsistent_origin")
    data = _measurements(shot, intrinsics)
    if len(data) < _MIN_SAMPLES:
        return unavailable("insufficient_observations")
    data[:, 0] -= shot.contact_s
    if data[-1, 0] < _MIN_SPAN_S - 1e-9:
        return unavailable("insufficient_observations")
    bracket = shot.last_rest_s - shot.contact_s, shot.first_motion_s - shot.contact_s
    if not -_MAX_GAP_S <= bracket[0] <= 0 < bracket[1] <= data[0, 0]:
        return unavailable("invalid_timing")
    # Leave room for finite differences at the latest possible contact.
    bracket = bracket[0], min(bracket[1], data[0, 0] - 2e-6)
    try:
        segment = _segment(scene, data, bracket)
        if not segment:
            return unavailable("inconsistent_motion")
        fit, states, rmse, ground = segment
        rows = data[: len(states) - 1]
        axes, speed_std, turn_std = _uncertainty(
            scene, shot, calibration, origin_std_m, rows, fit, states, ground
        )
        uncertainty = np.linalg.norm(axes, axis=1)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return unavailable("ill_conditioned")
    if (
        not np.isfinite(uncertainty).all()
        or np.max(uncertainty) > 2.0
        or speed_std > 0.15 * np.linalg.norm(states[0, 3:])
    ):
        return unavailable("high_uncertainty")
    bounce_s = None
    if not ground and len(data) - len(rows) >= _MIN_SAMPLES:
        try:
            candidate = _try_bounce(
                scene, data, bracket, fit, states, axes, shot, calibration, origin_std_m
            )
            if candidate:
                fit, states, rmse, axes, uncertainty, speed_std = candidate
                rows = data
                bounce_s = shot.contact_s + fit.x[8]
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass  # Keep the already supported inbound flight.
    end = "last_observation" if len(data) == len(shot.observations) else "gap"
    turn = fit.x[3]
    times = shot.contact_s + np.r_[fit.x[4], rows[:, 0]]
    return Trajectory(
        status="estimated",
        model="ground" if ground else "airborne",
        end_reason="impact" if len(rows) < len(data) else end,
        samples=[
            FlightSample(
                timestamp_s=t,
                position_m=s[:3],
                velocity_mps=s[3:],
                uncertainty_m=u,
                axis_uncertainty_m=a,
            )
            for t, s, u, a in zip(times, states, uncertainty, axes, strict=True)
        ],
        reprojection_rmse_px=rmse,
        diameter_count=np.count_nonzero(rows[:, 3]),
        speed_std_mps=speed_std,
        drag_per_m=fit.x[2],
        bounce_s=bounce_s,
        lateral_acceleration_mps2=turn * np.hypot(*fit.x[:2])
        if bounce_s is None and abs(turn) > 2 * turn_std
        else None,
    )
