"""Evidence-gated measurements from the first supported flight segment."""

from math import hypot

import numpy as np

from .schemas import ShotMetrics
from .trajectory import Trajectory


def _crossing(times, xyz, errors, result, width, height, radius):
    """Resolve the first approach. Never project past the observed time range."""
    z = xyz[:, 2]
    depth = errors[:, 2]
    candidates = np.flatnonzero((z[:-1] < 0) & (z[1:] >= 0))
    if not len(candidates):
        result.reasons["outcome"] = "no_observed_crossing"
        return None
    i = int(candidates[0])
    # A reversal before clearance cannot be rescued by an unrelated later pass.
    end = i + 1
    while end + 1 < len(z) and z[end + 1] >= z[end]:
        end += 1
    dz = z[i + 1] - z[i]
    alpha = -z[i] / dz
    xy = xyz[i, :2] + alpha * (xyz[i + 1, :2] - xyz[i, :2])
    crossing = times[i] + alpha * (times[i + 1] - times[i])
    if (
        times[i + 1] - times[i] > 0.08
        or z[end] <= depth[end]
        or not np.any(z[: i + 1] < -depth[: i + 1])
    ):
        result.reasons["outcome"] = "uncertain_crossing"
        return None
    # A depth error also displaces the inferred crossing on oblique paths.
    slope = np.abs(xyz[i + 1, :2] - xyz[i, :2]) / dz
    uncertainty = np.max(errors[i : i + 2, :2], axis=0) + max(depth[i : i + 2]) * slope
    if max(uncertainty) <= 0.5:
        result.placement_m = tuple(xy)
    else:
        result.reasons["placement_m"] = "uncertain_placement"
    result.flight_time_s = crossing - times[0]

    # Bound the entire swept sphere while any part of it straddles the plane.
    # Evaluate each linear segment up to the first reliable far-side clearance.
    start = i
    while start and z[start] >= -radius - depth[start]:
        start -= 1
    clear = np.flatnonzero(z[i + 1 : end + 1] > radius + depth[i + 1 : end + 1])
    if not len(clear) or z[start] >= -radius - depth[start]:
        result.reasons["outcome"] = "whole_ball_not_observed"
        return crossing
    stop = int(i + 1 + clear[0])
    bounds = []
    for j in range(start, stop):
        span = z[j + 1] - z[j]
        if span <= 0 or times[j + 1] - times[j] > 0.08:
            result.reasons["outcome"] = "uncertain_crossing"
            return crossing
        margin = radius + max(depth[j : j + 2])
        mx, my = radius + np.max(errors[j : j + 2, :2], axis=0)
        for plane in (-margin, margin):
            fraction = np.clip((plane - z[j]) / span, 0, 1)
            x, y = xyz[j, :2] + fraction * (xyz[j + 1, :2] - xyz[j, :2])
            # The ground supports rolling shots. Only the posts and bar
            # constrain clearance above the playing surface.
            bounds.append((width / 2 - x, width / 2 + x, height - y, mx, mx, my))
    margins = np.asarray(bounds)
    inside = margins[:, :3] - margins[:, 3:]
    outside = margins[:, :3] + margins[:, 3:]
    if np.all(inside > 0):
        result.outcome = "goal"
    elif np.any(np.all(outside < 0, axis=0)):
        result.outcome = "miss"
    else:
        result.frame_contact = "possible"
        result.reasons["outcome"] = "frame_clearance_uncertain"
    return crossing


def measure_flight(
    result: ShotMetrics,
    flight: Trajectory,
    *,
    fps: float,
    goal_width_m: float,
    goal_height_m: float,
    ball_diameter_m: float,
):
    """Populate metrics over a common measured interval ending at crossing or loss."""
    if flight.status != "estimated" or len(flight.samples) < 2:
        result.reasons["trajectory"] = flight.reason or "insufficient_observations"
        return
    times = np.array([s.timestamp_s for s in flight.samples])
    xyz = np.array([s.position_m for s in flight.samples])
    velocity = np.array([s.velocity_mps for s in flight.samples])
    errors = np.array(
        [s.axis_uncertainty_m or (s.uncertainty_m,) * 3 for s in flight.samples]
    )
    if np.any(np.diff(times) <= 0) or not all(
        np.isfinite(a).all() for a in (times, xyz, velocity, errors)
    ):
        result.reasons["trajectory"] = "invalid_samples"
        return
    crossing = _crossing(
        times, xyz, errors, result, goal_width_m, goal_height_m, ball_diameter_m / 2
    )
    if crossing is not None:
        idx = np.searchsorted(times, crossing)
        t = (crossing - times[idx - 1]) / (times[idx] - times[idx - 1])
        for values in (xyz, velocity):
            values[idx] = values[idx - 1] + t * (values[idx] - values[idx - 1])
        times[idx] = crossing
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
    result.peak_speed_mps = float(np.linalg.norm(velocity, axis=1).max())
    # Maximum horizontal departure perpendicular to the endpoint chord.
    dx, dz = (xyz[-1] - xyz[0])[[0, 2]]
    if hypot(dx, dz) < 1 or elapsed < 0.15 or flight.lateral_acceleration_mps2 is None:
        result.reasons["curvature_m"] = "insufficient_lateral_evidence"
        return
    offsets = xyz - xyz[0]
    deviation = np.abs(offsets[:, 0] * dz - offsets[:, 2] * dx) / hypot(dx, dz)
    result.curvature_m = float(deviation.max())
