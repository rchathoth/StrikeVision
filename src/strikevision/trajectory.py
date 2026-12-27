"""Supported shot motion in goal-relative metres and decoded seconds."""

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import OptimizeResult, least_squares

from ._flight_model import _GRAVITY, Change, Scene, piecewise, weighted
from ._flight_uncertainty import Uncertainty, joint_noise, propagate
from .calibration.distance import BALL_DIAMETER_M
from .calibration.pose import goal_points
from .schemas import CalibrationReport, JointCalibration, MatrixRow, Point, ShotEvent

# Provisional evidence requirements. A short occlusion does not create samples.
_MAX_GAP_S = 0.08
_MIN_SAMPLES = 6
_MIN_SPAN_S = 0.15


class FlightSample(BaseModel):
    timestamp_s: float
    position_m: MatrixRow
    velocity_mps: MatrixRow
    uncertainty_m: float
    axis_uncertainty_m: MatrixRow | None = None


class Interaction(BaseModel):
    """Inferred impulse instant and inbound state, separate from measured samples."""

    kind: Literal["ground_bounce", "post", "crossbar", "rebound", "deflection"]
    sample: FlightSample


class Trajectory(BaseModel):
    status: Literal["estimated", "unavailable"]
    reason: str | None = None
    model: Literal["airborne", "ground"] | None = None
    end_reason: Literal["last_observation", "gap", "impact"] | None = None
    samples: list[FlightSample] = Field(default_factory=list)
    reprojection_rmse_px: float | None = None
    diameter_count: int = 0
    speed_std_mps: float | None = None
    contact_uncertainty_s: float | None = None
    crossing_uncertainty_m: Point | None = None
    lateral_acceleration_mps2: float | None = None
    drag_per_m: float | None = None
    bounce_s: float | None = None
    interactions: list[Interaction] = Field(default_factory=list)


@dataclass
class _Solution:
    fit: OptimizeResult
    states: np.ndarray
    rmse: float
    ground: bool
    rows: np.ndarray
    changes: tuple[Change, ...] = ()
    bounds: Uncertainty | None = None
    interactions: list[Interaction] = field(default_factory=list)

    def validate(self, scene, shot, calibration, origin_std):
        self.bounds = propagate(
            scene,
            shot,
            calibration,
            origin_std,
            self.rows,
            self.fit,
            self.states,
            self.ground,
            self.changes,
        )
        return self.bounds.supported(self.states)


def _measurements(shot, intrinsics):
    rows = []
    previous = shot.contact_s
    previous_frame = shot.last_rest_frame
    for row in shot.observations:
        point, t = row.point, row.timestamp_s
        ball = point.observation
        if (
            row.flags
            or row.track_id != shot.track_id
            or row.frame_index <= previous_frame
            or t is None
            or not 0 < t - previous <= _MAX_GAP_S
            or (row.width, row.height) != (intrinsics.width, intrinsics.height)
        ):
            break
        previous_frame = row.frame_index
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
        if size is not None and not 0 < size <= min(row.width, row.height):
            size = None
        if not 0 < ball.confidence <= 1:
            continue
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


def _bounds(bracket, ground):
    low = [-45, 0.1, 0, -1, bracket[0]]
    high = [45, 55, 0.06, 1, bracket[1]]
    if not ground:
        low.append(0)
        high.append(40)
    return low, high


def _linear_velocity(scene, rows, times, origin, ground):
    # Linear launch seed: the two perspective equations per ray, initially
    # ignoring drag, radial distortion and the small sphere-center correction.
    rays = (rows[:, 1:3] - scene.principal) / scene.focal
    equations = scene.axes[:2] - rays[:, :, None] * scene.axes[2]
    base = np.tile(origin - scene.camera, (len(rows), 1))
    if not ground:
        base[:, 1] -= 0.5 * _GRAVITY * times**2
    lhs = (equations * times[:, None, None]).reshape(-1, 3)
    rhs = -(equations * base[:, None, :]).sum(axis=2).ravel()
    return np.linalg.lstsq(lhs, rhs, rcond=None)[0]


def _fit(scene, rows, bracket, ground, *, clean=True):
    times = rows[:, 0]
    vx, vy, vz = _linear_velocity(scene, rows, times, scene.origin, ground)
    low, high = _bounds(bracket, ground)
    initial = [vx, vz, 0.01, 0, 0]
    if not ground:
        initial.append(vy)

    def residual(p):
        xyz = piecewise(p, times, scene.origin, ground, ())[0][1:, :3]
        pixels, sizes, _ = scene.project(xyz)
        return weighted(rows, pixels[4:], sizes)

    fit = least_squares(
        residual,
        np.clip(initial, low, high),
        bounds=(low, high),
        loss="soft_l1",
        f_scale=2,
        x_scale="jac",
        max_nfev=50,
    )
    states = piecewise(fit.x, times, scene.origin, ground, ())[0]
    checked = _checked_fit(scene, rows, fit, states, ground)
    if checked is not None:
        return _Solution(*checked, rows)
    if not clean or not fit.success:
        return None
    # The robust loss can fit through an isolated false detection. Refit once
    # without gross outliers only if flanked by good observations, preserving
    # the center when only its diameter failed. Never repair a new motion tail.
    n = len(rows)
    center = np.abs(fit.fun[: 2 * n]).reshape(-1, 2).max(axis=1)
    size = np.zeros(n)
    size[rows[:, 3] > 0] = np.abs(fit.fun[2 * n :])
    worst = np.maximum(center, size)
    bad = np.flatnonzero(worst > 5)
    if (
        not len(bad)
        or bad[0] == 0
        or bad[-1] == n - 1
        or np.any(worst[bad - 1] > 3)
        or np.any(worst[bad + 1] > 3)
    ):
        return None
    filtered = rows.copy()
    filtered[size > 5, 3] = 0
    filtered[size > 5, 4] *= 1.5 / 0.65
    filtered = filtered[center <= 5]
    if len(filtered) < _MIN_SAMPLES or np.any(np.diff(filtered[:, 0]) > _MAX_GAP_S):
        return None
    return _fit(scene, filtered, bracket, ground, clean=False)


def _checked_fit(scene, rows, fit, states, ground):
    pixels, _, camera = scene.project(states[1:, :3])
    rmse = np.sqrt(np.mean(np.sum((pixels[4:] - rows[:, 1:3]) ** 2, axis=1)))
    errors = fit.fun[: 2 * len(rows)].reshape(-1, 2)
    if (
        not fit.success
        or np.any(fit.active_mask[[0, 1, 3]])
        or fit.active_mask[2] > 0
        or (not ground and fit.active_mask[5] > 0)
        or not np.isfinite(states).all()
        or not np.isfinite(fit.fun).all()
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


def _frame_part(scene, position, uncertainty):
    """Only suggest possible frame contact within a physical ball radius."""
    x, y, z = position
    ex, ey, ez = uncertainty
    half = np.max(scene.corners[:, 0])
    height = np.max(scene.corners[:, 1])
    dz = max(0, abs(z) - ez)
    post = math.hypot(max(0, abs(abs(x) - half) - ex), max(0, y - height - ey), dz)
    bar = math.hypot(max(0, abs(x) - half - ex), max(0, abs(y - height) - ey), dz)
    if min(post, bar) <= scene.radius:
        return "post" if post < bar else "crossbar"
    return None


def _impact_fit(scene, data, bracket, previous, pitch, hit):
    """Jointly refine all arcs. Impact locations are shared continuously."""
    ground = previous.ground
    fit = previous.fit
    low, high = _bounds(bracket, ground)
    times = data[:, 0]
    earliest = max(_MIN_SPAN_S, times[_MIN_SAMPLES - 1])
    latest = min(times[-1] - _MIN_SPAN_S, times[-_MIN_SAMPLES])
    # An existing contact must stay on its side of the two impulses' midpoint.
    if previous.changes:
        midpoint = (fit.x[-1] + hit) / 2
        if midpoint <= earliest:
            return None
        low += [0.45, 0.2, earliest]
        high += [1.0, 0.95, midpoint]
        earliest = midpoint
    if latest <= earliest:
        return None
    hit = np.clip(hit, earliest, latest)
    if pitch:
        low += [0.45, 0.2]
        high += [1.0, 0.95]
        seed = [0.8, 0.65]
    else:
        # No assumed restitution or material for a frame/net interaction.
        # Estimate a new velocity, seeding it from measured rays.
        path, _ = piecewise(
            fit.x, np.array([hit]), scene.origin, ground, previous.changes
        )
        post = data[times > hit]
        seed = _linear_velocity(scene, post, post[:, 0] - hit, path[-1, :3], ground)
        if ground:
            seed = seed[[0, 2]]
        low += [-55] * len(seed)
        high += [55] * len(seed)
    low.append(earliest)
    high.append(latest)
    changes = (*previous.changes, Change(len(fit.x), pitch, ground))
    pitch_ids = [i for i, change in enumerate(changes) if change.pitch]

    def residual(p):
        motion, contacts = piecewise(p, times, scene.origin, ground, changes)
        pixels, sizes, _ = scene.project(motion[1:, :3])
        errors = weighted(data, pixels[4:], sizes)
        return np.r_[errors, (contacts[pitch_ids, 1] - scene.radius) / 0.001]

    joint = least_squares(
        residual,
        np.clip(np.r_[fit.x, seed, hit], low, high),
        bounds=(low, high),
        loss="soft_l1",
        f_scale=2,
        x_scale="jac",
        max_nfev=50,
    )
    motion, contacts = piecewise(joint.x, times, scene.origin, ground, changes)
    checked = _checked_fit(scene, data, joint, motion, ground)
    if not checked or joint.active_mask[changes[0].start :].any():
        return None
    splits = [np.searchsorted(times, joint.x[c.time_index]) for c in changes]
    for change, contact, split, end in zip(
        changes, contacts, splits, [*splits[1:], len(data)], strict=True
    ):
        adjacent = data[split - 2 : split + 2]
        outbound = motion[split + 1]
        if (
            split < _MIN_SAMPLES
            or end - split < _MIN_SAMPLES
            or np.count_nonzero(data[split:end, 3]) < _MIN_SAMPLES
            or times[end - 1] - times[split] < _MIN_SPAN_S - 1e-9
            or np.any(np.diff(adjacent[:, 0]) > 0.035)
            or np.any(np.diff(adjacent[:, 6]) != 1)
            or not np.any(adjacent[:2, 3])
            or not np.any(adjacent[2:, 3])
            or np.any(motion[: split + 1, 5] <= 0)
            or np.linalg.norm(outbound[3:]) > np.linalg.norm(contact[3:])
        ):
            return None
        if change.pitch and (
            abs(contact[1] - scene.radius) > 0.002
            or contact[4] > -1
            or outbound[4] < 0.6
            or np.any(motion[split + 1 : end + 1, 5] <= 0)
        ):
            return None
    return _Solution(joint, motion, checked[2], ground, data, changes), contacts, splits


def _try_impact(scene, data, bracket, previous, shot, calibration, origin_std):
    """Separate a pitch bounce, frame deflection or supported depth reversal."""
    states = previous.states
    count = len(previous.rows)
    if len(data) < 2 * _MIN_SAMPLES or data[-1, 0] < 2 * _MIN_SPAN_S:
        return None
    end = states[-1]
    axes = previous.bounds.axes
    ground = previous.ground
    fit = previous.fit
    pitch = (
        not ground
        and end[4] < -1
        and end[1] - scene.radius < 0.15
        and end[2] + axes[-1, 2] < -scene.radius
    )
    extras = 3 if pitch or ground else 4
    penalty = extras * math.log(len(fit.fun))
    # For a competing fit over the very same data, use the Schwarz penalty
    # for the extra parameters to avoid inventing unnecessary interactions.
    if count == len(data) and 2 * fit.cost <= penalty:
        return None
    if pitch:
        hit = data[count - 1, 0] + (scene.radius - end[1]) / end[4]
    else:
        if end[5] <= 0 or end[2] + axes[-1, 2] + scene.radius < 0:
            return None
        if count == len(data) or data[-1, 0] - data[count - 1, 0] < _MIN_SPAN_S:
            hit = data[count - 1, 0] - end[2] / end[5]
        else:
            hit = (data[count - 1, 0] + data[count, 0]) / 2
    if previous.changes and hit - previous.fit.x[-1] < _MIN_SPAN_S:
        return None

    def attempt(n):
        return _impact_fit(scene, data[:n], bracket, previous, pitch, hit)

    candidate = attempt(len(data))
    if candidate is None and pitch and count < len(data):
        # A second impact can invalidate only the tail. Keep the longest
        # supported continuation after a resolved pitch contact.
        first_post = np.searchsorted(data[:, 0], hit)
        left = max(
            first_post + _MIN_SAMPLES,
            np.searchsorted(data[:, 0], hit + _MIN_SPAN_S) + 1,
        )
        right = len(data) - 1
        while left <= right:
            mid = (left + right) // 2
            trial = attempt(mid)
            if trial:
                candidate = trial
                left = mid + 1
            else:
                right = mid - 1
    if candidate is None:
        return None
    solution, contacts, splits = candidate
    if count == len(data) and 2 * (fit.cost - solution.fit.cost) <= penalty:
        return None
    # If the single arc absorbed part of a rebound, its launch can be biased
    # even when the outbound direction remains uncertain. Preserve a separately
    # supported prefix ending before the observed change.
    fallback = None
    if not previous.changes and not pitch and splits[0] < count:
        inbound = _fit(scene, data[: splits[0]], bracket, ground, clean=False)
        if inbound and inbound.validate(scene, shot, calibration, origin_std):
            fallback = inbound
    if not solution.validate(scene, shot, calibration, origin_std):
        return fallback
    bounds = solution.bounds
    for i, (change, incoming, split) in enumerate(
        zip(solution.changes, contacts, splits, strict=True)
    ):
        pos = solution.states[split + 1 :]
        errors = bounds.hit_bounds[i]
        if change.pitch:
            if (
                pos[0, 2] + bounds.axes[split + 1, 2] >= -scene.radius
                or np.max(pos[:, 1] - bounds.axes[split + 1 :, 1])
                <= scene.radius + 0.03
            ):
                return fallback
            kind = "ground_bounce"
        else:
            kind = _frame_part(scene, incoming[:3], errors)
            if not kind:
                # Direction is observable, the material that caused a
                # rebound (e.g. net versus another surface) is not.
                if incoming[2] - errors[2] <= scene.radius:
                    return fallback
                kind = "rebound" if pos[0, 5] < 0 else "deflection"
            if (
                np.linalg.norm(pos[0, 3:] - incoming[3:]) <= 2 * bounds.impulse_std
                or abs(pos[0, 5]) <= 2 * bounds.outbound_z_std
            ):
                return fallback
        impact = FlightSample(
            timestamp_s=shot.contact_s + solution.fit.x[change.time_index],
            position_m=incoming[:3],
            velocity_mps=incoming[3:],
            axis_uncertainty_m=errors,
            uncertainty_m=np.linalg.norm(errors),
        )
        solution.interactions.append(Interaction(kind=kind, sample=impact))
    common = min(count, splits[-1]) + 1
    if np.any(
        np.abs(solution.states[:common, :3] - states[:common, :3])
        > axes[:common] + bounds.axes[:common]
    ):
        return fallback
    return solution


def _segment(scene, data, bracket):
    """Keep only a prefix consistent with one motion model, before any impact."""
    minimum = max(_MIN_SAMPLES, np.searchsorted(data[:, 0], _MIN_SPAN_S - 1e-9) + 1)

    def attempt(n):
        rows = data[:n]
        fit = _fit(scene, rows, bracket, False)
        if fit is None:
            fit = _fit(scene, rows, bracket, True)
        return (fit, n) if fit else None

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


def reconstruct(
    shot: ShotEvent,
    calibration: CalibrationReport,
    origin_m: MatrixRow,
    *,
    ball_diameter_m: float = BALL_DIAMETER_M,
    radial_k1: float = 0.0,
    origin_std_m: float = 0.0,
    joint: JointCalibration | None = None,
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
    scene = Scene(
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
        not np.isfinite(
            [
                *origin_m,
                *k.ravel(),
                radial_k1,
                *scene.camera,
                *scene.axes.ravel(),
                pose.reprojection_rmse_px,
            ]
        ).all()
        or not np.allclose(scene.axes @ scene.axes.T, np.eye(3))
        or np.linalg.det(scene.axes) >= 0
        or scene.camera[1] <= 0
        or scene.camera[2] >= 0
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
        scene.camera_noise = joint_noise(joint, origin_m)
        segment = _segment(scene, data, bracket)
        if not segment:
            return unavailable("inconsistent_motion")
        solution, stop = segment
        data = np.vstack((solution.rows, data[stop:]))
        if not solution.validate(scene, shot, calibration, origin_std_m):
            return unavailable("high_uncertainty")
    except (ValueError, np.linalg.LinAlgError, ArithmeticError):
        return unavailable("ill_conditioned")
    # A second impulse is admissible only after an independently supported
    # pitch bounce, never after a goal-area reversal or unsupported tail.
    for _ in range(2):
        try:
            trial = _try_impact(
                scene, data, bracket, solution, shot, calibration, origin_std_m
            )
        except (ValueError, np.linalg.LinAlgError, ArithmeticError):
            break
        if not trial:
            break
        solution = trial
        if (
            not solution.changes
            or not solution.changes[-1].pitch
            or len(solution.rows) == len(data)
        ):
            break
    fit, rows, bounds = solution.fit, solution.rows, solution.bounds
    bounce_s = next(
        (
            i.sample.timestamp_s
            for i in solution.interactions
            if i.kind == "ground_bounce"
        ),
        None,
    )
    end = "last_observation" if len(data) == len(shot.observations) else "gap"
    turn = fit.x[3]
    times = shot.contact_s + np.r_[fit.x[4], rows[:, 0]]
    return Trajectory(
        status="estimated",
        model="ground" if solution.ground else "airborne",
        end_reason="impact" if len(rows) < len(data) else end,
        samples=[
            FlightSample(
                timestamp_s=t,
                position_m=s[:3],
                velocity_mps=s[3:],
                uncertainty_m=np.linalg.norm(a),
                axis_uncertainty_m=a,
            )
            for t, s, a in zip(times, solution.states, bounds.axes, strict=True)
        ],
        reprojection_rmse_px=solution.rmse,
        diameter_count=np.count_nonzero(rows[:, 3]),
        speed_std_mps=bounds.speed_std,
        contact_uncertainty_s=bounds.contact_error,
        crossing_uncertainty_m=bounds.plane_bounds,
        drag_per_m=fit.x[2],
        bounce_s=bounce_s,
        interactions=solution.interactions,
        lateral_acceleration_mps2=turn * np.hypot(*fit.x[:2])
        if bounce_s is None and abs(turn) > 2 * bounds.turn_std
        else None,
    )
