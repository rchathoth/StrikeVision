"""Evidence-gated measurements of a supported, possibly piecewise flight."""

from math import hypot, isfinite

import numpy as np

from .schemas import ShotMetrics
from .trajectory import _MAX_GAP_S, Trajectory


def _passage(times, xyz, errors, start, stop, radius):
    """Bound center crossings and the swept sphere against each opening edge.

    At plane distance d the sphere's intersection has radius sqrt(r² - d²).
    For each signed coordinate maximize its linear motion plus this radius.
    Allow independent per-axis errors at every point, retaining the larger
    endpoint bound for each segment. This also covers oblique trajectories.
    """
    lower, upper = [], []
    extents = []
    for j in range(start, stop):
        x, y, z = xyz[j]
        dx, dy, dz = xyz[j + 1] - xyz[j]
        ex, ey, ez = np.max(errors[j : j + 2], axis=0)
        if dz <= 0 or times[j + 1] - times[j] > _MAX_GAP_S:
            return None
        # Every plausible center-plane intersection in this segment.
        for plane in (max(z, -ez), min(z + dz, ez)):
            if z <= plane <= z + dz and -ez <= plane <= ez:
                t = (plane - z) / dz
                center = np.array(
                    [x + dx * t, y + dy * t, times[j] + t * (times[j + 1] - times[j])]
                )
                lower.append(center - [ex, ey, 0])
                upper.append(center + [ex, ey, 0])
        lo, hi = max(z, -radius - ez), min(z + dz, radius + ez)
        if lo > hi:
            continue
        slope = np.array([dx, -dx, dy, -dy]) / dz
        # The stationary point for c + slope * d + sqrt(r² - d²)
        # is r * slope / hypot(1, slope), shifted by depth uncertainty.
        optimum = np.sign(slope) * ez + radius * slope / np.hypot(1, slope)
        depth = np.clip(optimum, lo, hi)
        distance = np.maximum(0, np.abs(depth) - ez)
        span = np.sqrt(np.maximum(0, radius**2 - distance**2))
        extents.append([x, -x, y, -y] + slope * (depth - z) + span + [ex, ex, ey, ey])
    if not lower or not extents:
        return None
    return np.min(lower, axis=0), np.max(upper, axis=0), np.max(extents, axis=0)


def _crossing(
    times,
    xyz,
    errors,
    result,
    width,
    height,
    radius,
    contact_error=0.0,
    plane_bounds=None,
    inferred=(),
):
    """Resolve the first approach. Never project past the observed time range."""
    z, depth = xyz[:, 2], errors[:, 2]
    candidates = np.flatnonzero((z[:-1] < 0) & (z[1:] >= 0))
    if not len(candidates):
        result.reasons["outcome"] = "no_observed_crossing"
        return None
    i = int(candidates[0])
    # An unrelated second approach cannot rescue incomplete clearance.
    start = i
    while start and z[start] >= -radius - depth[start] and z[start - 1] < z[start]:
        start -= 1
    end = i + 1
    while end + 1 < len(z) and z[end] <= radius + depth[end] and z[end + 1] > z[end]:
        end += 1
    # A fitted contact may lie between two real measurements. It can shape
    # the interpolant, but cannot by itself prove the ball crossed the plane.
    support_end = end + 1 if end in inferred else end
    if z[support_end] <= depth[support_end] or z[start] >= -depth[start]:
        result.reasons["outcome"] = "uncertain_crossing"
        return None
    passage = _passage(times, xyz, errors, start, end, radius)
    if passage is None:
        result.reasons["outcome"] = "uncertain_crossing"
        return None
    low, high, extents = passage
    alpha = -z[i] / (z[i + 1] - z[i])
    xy = xyz[i, :2] + alpha * (xyz[i + 1, :2] - xyz[i, :2])
    crossing = times[i] + alpha * (times[i + 1] - times[i])
    nominal = np.r_[xy, crossing]
    uncertainty = np.maximum(nominal - low, high - nominal)
    if plane_bounds is not None:
        uncertainty[:2] = plane_bounds
    if max(uncertainty[:2]) <= 0.5:
        result.placement_m = tuple(xy)
        result.placement_uncertainty_m = tuple(uncertainty[:2])
    else:
        result.reasons["placement_m"] = "uncertain_placement"
    result.flight_time_s = crossing - times[0]
    result.flight_time_uncertainty_s = uncertainty[2] + contact_error
    if (
        z[start] >= -radius - depth[start]
        or z[end] <= radius + depth[end]
        or z[support_end] <= radius + depth[support_end]
    ):
        result.reasons["outcome"] = "whole_ball_not_observed"
        return crossing
    # Ground support is allowed. For a miss the sphere must stay wholly
    # outside one and the same edge during the entire passage.
    right, left, up, down = extents
    if max(right, left) < width / 2 and up < height:
        result.outcome = "goal"
    elif -min(right, left) > width / 2 or -down > height:
        result.outcome = "miss"
    else:
        result.frame_contact = "possible"
        result.reasons["outcome"] = "frame_clearance_uncertain"
    return crossing


def measure_flight(
    result: ShotMetrics,
    flight: Trajectory,
    *,
    fps: float | None,
    goal_width_m: float,
    goal_height_m: float,
    ball_diameter_m: float,
):
    """Populate metrics over a common measured interval ending at crossing or loss."""
    if not all(
        isfinite(d) and d > 0 for d in (goal_width_m, goal_height_m, ball_diameter_m)
    ):
        raise ValueError("Expected positive finite ball and goal dimensions")
    if fps is None or not isfinite(fps) or fps <= 0:
        result.reasons["timing"] = "unknown_capture_rate"
        return
    if fps < 30 - 1e-6:
        result.reasons["timing"] = "below_30_fps"
        return
    if flight.status != "estimated" or len(flight.samples) < 2:
        result.reasons["trajectory"] = flight.reason or "insufficient_observations"
        return
    samples = flight.samples
    times = np.array([s.timestamp_s for s in samples])
    contact_error = flight.contact_uncertainty_s or 0
    plane_error = flight.crossing_uncertainty_m or (0, 0)
    if (
        not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or any(not isfinite(e) or e < 0 for e in (*plane_error, contact_error))
        or any(not isfinite(s.uncertainty_m) or s.uncertainty_m < 0 for s in samples)
    ):
        result.reasons["trajectory"] = "invalid_samples"
        return
    # Never let an inferred impact bridge an unobserved interval. Include its
    # location in the path length so the corner is not cut across the collision.
    gaps = np.flatnonzero(np.diff(times) > _MAX_GAP_S)
    if len(gaps):
        samples = samples[: gaps[0] + 1]
    if len(samples) < 2:
        result.reasons["trajectory"] = "insufficient_interval"
        return
    inferred = []
    end_impact = None
    for event in sorted(flight.interactions, key=lambda x: x.sample.timestamp_s):
        impact = event.sample
        if not times[0] < impact.timestamp_s < samples[-1].timestamp_s:
            continue
        idx = np.searchsorted(times, impact.timestamp_s)
        if times[idx] != impact.timestamp_s:
            samples = [*samples[:idx], impact, *samples[idx:]]
            times = np.insert(times, idx, impact.timestamp_s)
            inferred.append(idx)
        if event.kind in ("post", "crossbar"):
            result.frame_contact = "possible"
        if event.kind != "ground_bounce":
            end_impact = impact
    times = np.array([s.timestamp_s for s in samples])
    xyz = np.array([s.position_m for s in samples])
    velocity = np.array([s.velocity_mps for s in samples])
    errors = np.array([s.axis_uncertainty_m or (s.uncertainty_m,) * 3 for s in samples])
    radius = ball_diameter_m / 2
    if (
        not all(np.isfinite(a).all() for a in (xyz, velocity, errors))
        or np.any(errors < 0)
        or np.any(xyz[:, 1] + errors[:, 1] < radius - 1e-9)
    ):
        result.reasons["trajectory"] = "invalid_samples"
        return
    crossing = _crossing(
        times,
        xyz,
        errors,
        result,
        goal_width_m,
        goal_height_m,
        radius,
        contact_error,
        flight.crossing_uncertainty_m,
        inferred,
    )
    endpoint = crossing
    if end_impact and endpoint is None:
        endpoint = end_impact.timestamp_s
    if endpoint is not None:
        idx = np.searchsorted(times, endpoint)
        t = (endpoint - times[idx - 1]) / (times[idx] - times[idx - 1])
        for values in (xyz, velocity):
            values[idx] = values[idx - 1] + t * (values[idx] - values[idx - 1])
        times[idx] = endpoint
        times, xyz, velocity = times[: idx + 1], xyz[: idx + 1], velocity[: idx + 1]
    elapsed = times[-1] - times[0]
    if elapsed <= 0:
        result.reasons["speed"] = "insufficient_interval"
        return
    result.average_speed_mps = float(
        np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum() / elapsed
    )
    result.speed_interval_s = (times[0], times[-1])
    if fps < 60 - 1e-6:
        result.reasons["advanced"] = "below_60_fps"
        return
    peak = float(np.linalg.norm(velocity, axis=1).max())
    if peak < result.average_speed_mps and not np.isclose(
        peak, result.average_speed_mps
    ):
        result.reasons["peak_speed_mps"] = "inconsistent_velocity"
    else:
        result.peak_speed_mps = peak
    # Maximum horizontal departure perpendicular to the endpoint chord.
    dx, dz = (xyz[-1] - xyz[0])[[0, 2]]
    turn = flight.lateral_acceleration_mps2
    if (
        hypot(dx, dz) < 1
        or elapsed < 0.15
        or not turn
        or not isfinite(turn)
        or flight.bounce_s is not None
        or (end_impact and end_impact.timestamp_s <= times[-1])
    ):
        result.reasons["curvature_m"] = "insufficient_lateral_evidence"
        return
    offsets = xyz - xyz[0]
    deviation = np.abs(offsets[:, 0] * dz - offsets[:, 2] * dx) / hypot(dx, dz)
    result.curvature_m = float(deviation.max())
