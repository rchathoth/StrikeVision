import json

import numpy as np
import pytest
from scipy.integrate import odeint
from test_pose import K, project

from strikevision.calibration.joint import joint_calibration
from strikevision.calibration.pose import estimate_pose
from strikevision.metrics import measure_flight
from strikevision.schemas import (
    BallCandidate,
    CalibrationReport,
    Opening,
    ShotEvent,
    ShotMetrics,
    StationaryBall,
    TrackedFrame,
    TrackPoint,
)
from strikevision.trajectory import reconstruct

ORIGIN = (0, 0, -11)
LAUNCH = (2, 5, 22)


def _shot(
    camera=(6, 2, -23),
    fps=60,
    duration=0.65,
    drag=0,
    turn=0,
    diameter=0.22,
    k1=0,
    sizes=True,
    ground=False,
    noise=0,
    impact=None,
    bounce=None,
    bounce_launch_y=1.8,
    launch_mps=None,
    impulses=(),
):
    """Use an independent ODE solver and a sampled sphere silhouette."""
    corners, axes = project(camera, roll=0.06)
    opening = Opening.from_polygon(corners)
    calibration = CalibrationReport(
        goal_status="candidate",
        opening=opening,
        goal_width_m=7.32,
        goal_height_m=2.44,
        intrinsics=K,
        solution=estimate_pose(opening, K),
    )
    rng = np.random.default_rng(322)
    times = np.r_[0, np.arange(1, int(fps * duration) + 1) / fps - 0.3 / fps]

    def derivatives(state, t):
        velocity = state[3:]
        acceleration = turn * np.cross([0, 1, 0], velocity)
        if not ground:
            acceleration[1] -= 9.81
        acceleration -= drag * velocity * np.linalg.norm(velocity)
        return [*velocity, *acceleration]

    launch = [2, 0, 22] if ground else LAUNCH
    if bounce:
        launch = [2, bounce_launch_y, 22]
    if launch_mps is not None:
        launch = launch_mps
    radius = diameter / 2
    states = odeint(derivatives, [0, radius, -11, *launch], times)
    initial, previous = states[0], 0
    for hit, velocity in impulses:
        contact = odeint(derivatives, initial, [0, hit - previous])[-1, :3]
        initial = [*contact, *velocity]
        after = times > hit
        states[after] = odeint(derivatives, initial, np.r_[0, times[after] - hit])[1:]
        previous = hit
    if bounce:
        hit = 2 * launch[1] / 9.81
        p = np.array([2 * hit, radius, -11 + 22 * hit])
        v = np.array([2, launch[1], 22]) * bounce
        after = times > hit
        states[after] = odeint(derivatives, [*p, *v], np.r_[0, times[after] - hit])[1:]
    if impact:
        i = np.searchsorted(times, impact)
        states[i:, :3] = states[i, :3] + (times[i:] - times[i])[:, None] * [-1, 0, -14]
    rows = []
    for i, (t, xyz) in enumerate(zip(times, states[:, :3], strict=True)):
        center = axes @ (xyz - camera)
        depth = np.linalg.norm(center)
        axis = center / depth
        right = np.cross(axis, [0, 1, 0])
        right /= np.linalg.norm(right)
        angles = np.arange(256)[:, None] * 2 * np.pi / 256
        circle = np.cos(angles) * right + np.sin(angles) * np.cross(axis, right)
        fraction = 1 - (radius / depth) ** 2
        rim = fraction * center + radius * np.sqrt(fraction) * circle
        xy = rim[:, :2] / rim[:, 2:]
        pixels = 1000 * xy * (1 + k1 * (xy**2).sum(axis=1, keepdims=True)) + [960, 540]
        u, v = pixels.T
        area = abs(u @ np.roll(v, 1) - v @ np.roll(u, 1)) / 2
        size = 2 * np.sqrt(area / np.pi) + rng.normal(0, noise)
        x, y = (pixels.min(axis=0) + pixels.max(axis=0)) / 2 + rng.normal(0, noise, 2)
        if i == 0:
            setup = StationaryBall(
                first_frame=0,
                last_frame=15,
                center=(x, y),
                diameter_px=size if sizes else None,
            )
            continue
        candidate = BallCandidate(
            box_xyxy=(x - size / 2, y - size / 2, x + size / 2, y + size / 2),
            center=(x, y),
            confidence=0.9,
            measurement="circle" if sizes else "too_small",
            diameter_px=size if sizes else None,
        )
        rows.append(
            TrackedFrame(
                frame_index=i + 15,
                timestamp_s=t + 1,
                width=1920,
                height=1080,
                flags=[],
                track_id=1,
                crop_attempted=False,
                point=TrackPoint(source="full", center=(x, y), observation=candidate),
            )
        )
    shot = ShotEvent(
        shot_id=1,
        track_id=1,
        setup=setup,
        origin_px=setup.center,
        last_rest_frame=15,
        last_rest_s=1 - 0.3 / fps,
        contact_s=1 + 0.2 / fps,
        first_motion_frame=16,
        first_motion_s=rows[0].timestamp_s,
        confirmed_frame=19,
        observations=rows,
        last_observed_frame=rows[-1].frame_index,
        last_observed_s=rows[-1].timestamp_s,
        end_reason="end_of_stream",
        review_end_frame=rows[-1].frame_index,
    )
    return shot, calibration, states


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_ballistic_flight_refines_contact_inside_bracket(fps):
    shot, calibration, states = _shot(fps=fps)
    result = reconstruct(shot, calibration, ORIGIN)
    assert result.status == "estimated", result.reason
    assert result.model == "airborne"
    assert result.end_reason == "last_observation"
    assert result.samples[0].timestamp_s == pytest.approx(1, abs=0.0001)
    assert result.samples[0].velocity_mps == pytest.approx(LAUNCH, abs=0.01)
    assert result.samples[-1].position_m == pytest.approx(states[-1, :3], abs=0.005)
    assert result.diameter_count == len(shot.observations)
    assert result.lateral_acceleration_mps2 is None
    assert result.speed_std_mps > 0
    json.loads(result.model_dump_json())


@pytest.mark.parametrize("camera", [(6, 1.4, -22), (-7, 1.6, -23), (4, 1.2, -25)])
@pytest.mark.parametrize("ground", [False, True])
def test_noisy_diagonal_shots_and_component_uncertainty(camera, ground):
    shot, calibration, states = _shot(camera=camera, ground=ground, noise=0.4)
    result = reconstruct(shot, calibration, ORIGIN, origin_std_m=0.5)
    assert result.model == ("ground" if ground else "airborne"), result.reason
    final = result.samples[-1]
    assert np.linalg.norm(final.axis_uncertainty_m) == pytest.approx(
        final.uncertainty_m
    )
    assert min(final.axis_uncertainty_m) >= 0
    assert np.linalg.norm(final.position_m - states[-1, :3]) < final.uncertainty_m
    assert result.samples[0].velocity_mps == pytest.approx(states[0, 3:], abs=0.6)
    assert 0 < result.reprojection_rmse_px < 1.5


def test_drag_turn_and_partial_size_observations():
    shot, calibration, states = _shot(
        fps=120, drag=0.012, turn=0.3, diameter=0.19, k1=-0.06, noise=0.4
    )
    for row in shot.observations[::4]:
        row.point.observation.measurement = "elongated"
        row.point.observation.diameter_px = None
    result = reconstruct(
        shot,
        calibration,
        ORIGIN,
        origin_std_m=0.3,
        ball_diameter_m=0.19,
        radial_k1=-0.06,
    )
    assert result.status == "estimated", result.reason
    assert result.diameter_count < len(shot.observations)
    assert len(result.samples) == 1 + len(shot.observations)
    assert result.drag_per_m == pytest.approx(0.012, abs=0.005)
    assert result.lateral_acceleration_mps2 == pytest.approx(
        0.3 * np.hypot(2, 22), abs=1
    )
    assert result.samples[-1].position_m == pytest.approx(states[-1, :3], abs=0.3)


def test_contact_and_measured_times_only_through_short_gap():
    shot, calibration, _ = _shot()
    rows = shot.observations
    rows[8].point = TrackPoint(source="predicted", center=rows[8].point.center)
    del rows[25:32]
    result = reconstruct(shot, calibration, ORIGIN)
    assert result.end_reason == "gap", result.reason
    assert [s.timestamp_s for s in result.samples[1:]] == pytest.approx(
        [row.timestamp_s for row in rows[:25] if row.point.source == "full"]
    )


def test_rebound_trims_tail_without_extrapolating():
    shot, calibration, _ = _shot(impact=0.5)
    result = reconstruct(shot, calibration, ORIGIN)
    assert result.end_reason == "impact", result.reason
    assert result.samples[-1].timestamp_s == pytest.approx(1.5, abs=1 / 60)
    assert all(sample.velocity_mps[2] > 0 for sample in result.samples)


def test_missing_or_inconsistent_geometry():
    shot, calibration, _ = _shot()
    with pytest.raises(ValueError, match="diameter"):
        reconstruct(shot, calibration, ORIGIN, ball_diameter_m=0)
    assert reconstruct(shot, calibration, (0, 0, -30)).reason == "invalid_geometry"
    assert reconstruct(shot, calibration, (3, 0, -11)).reason == "inconsistent_origin"
    calibration.solution.status = "ambiguous"
    assert reconstruct(shot, calibration, ORIGIN).reason == "missing_calibration"


def test_reject_short_ill_constrained_and_corrupted_tracks():
    shot, calibration, _ = _shot(sizes=False)
    result = reconstruct(shot, calibration, ORIGIN)
    assert result.reason == "high_uncertainty"
    assert result.samples == []
    shot.observations = shot.observations[:6]
    assert reconstruct(shot, calibration, ORIGIN).reason == "insufficient_observations"
    shot, calibration, _ = _shot(duration=0.3)
    for row in shot.observations:
        row.point.observation.diameter_px *= 2
    result = reconstruct(shot, calibration, ORIGIN)
    assert result.reason == "inconsistent_motion"
    assert not result.samples


@pytest.mark.parametrize("ground", [False, True])
def test_uncertainty_is_repeatable_and_sensitive_to_camera_jitter(ground):
    shot, calibration, _ = _shot(ground=ground, noise=0.4, drag=0.01)
    del shot.observations[5:7]  # Keep a short gap in the integration grid.
    steady = reconstruct(shot, calibration, ORIGIN, origin_std_m=0.35)
    assert steady.status == "estimated"
    assert steady == reconstruct(shot, calibration, ORIGIN, origin_std_m=0.35)
    calibration.corner_jitter_px = 1
    noisy = reconstruct(shot, calibration, ORIGIN, origin_std_m=0.35)
    assert noisy.status == "estimated"
    assert noisy.samples[-1].uncertainty_m > steady.samples[-1].uncertainty_m
    assert [s.timestamp_s for s in noisy.samples[1:]] == pytest.approx(
        [row.timestamp_s for row in shot.observations]
    )
    if ground:
        assert all(s.axis_uncertainty_m[1] == 0 for s in noisy.samples)


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_resolve_observed_ground_bounce_before_goal(fps):
    shot, calibration, states = _shot(fps=fps, bounce=(0.85, 0.82, 0.85), noise=0.25)
    result = reconstruct(shot, calibration, ORIGIN, origin_std_m=0.3)
    assert result.bounce_s == pytest.approx(1 + 2 * 1.8 / 9.81, abs=0.004)
    assert result.lateral_acceleration_mps2 is None
    times = [s.timestamp_s for s in result.samples]
    assert times[1:] == pytest.approx([r.timestamp_s for r in shot.observations])
    i = np.searchsorted(times, result.bounce_s)
    before, after = result.samples[i - 1 : i + 1]
    assert before.velocity_mps[1] < 0 < after.velocity_mps[1]
    assert before.position_m[2] < after.position_m[2] < 0
    assert result.samples[-1].position_m == pytest.approx(states[-1, :3], abs=0.12)
    assert (
        result.samples[-1].position_m[2]
        > 0.11 + result.samples[-1].axis_uncertainty_m[2]
    )


@pytest.mark.parametrize("fault", ["loss", "reversal", "near_goal", "short_tail"])
def test_no_continuation_across_unresolved_bounce(fault):
    bounce = (-0.85, 0.82, -0.85) if fault == "reversal" else (0.85, 0.82, 0.85)
    shot, calibration, _ = _shot(
        bounce=bounce,
        bounce_launch_y=2.4 if fault == "near_goal" else 1.8,
        duration=0.45 if fault == "short_tail" else 0.68,
    )
    if fault == "loss":
        del shot.observations[21]
    result = reconstruct(shot, calibration, ORIGIN, origin_std_m=0.3)
    assert result.status == "estimated"
    assert result.bounce_s is None
    assert result.end_reason == "impact"
    assert result.samples[-1].position_m[2] < 0


def _score(flight, fps=60):
    result = ShotMetrics(shot_id=1)
    measure_flight(
        result,
        flight,
        fps=fps,
        goal_width_m=7.32,
        goal_height_m=2.44,
        ball_diameter_m=0.22,
    )
    return result


@pytest.mark.parametrize("source", ["center", "size"])
def test_isolated_corruption_recovers_only_measured_evidence(source):
    shot, calibration, _ = _shot(noise=0.2)
    row = shot.observations[13]
    if source == "size":
        row.point.observation.diameter_px *= 2
    else:
        x, y = row.point.observation.center
        row.point.observation.center = (x + 35, y - 15)
    result = reconstruct(shot, calibration, ORIGIN, origin_std_m=0.3)
    assert _score(result).outcome == "goal"
    assert result.diameter_count == len(shot.observations) - 1
    assert (row.timestamp_s in [s.timestamp_s for s in result.samples]) == (
        source == "size"
    )
    assert not result.interactions


@pytest.mark.parametrize(
    ("target", "outgoing", "kind", "outcome"),
    [
        ((3.66, 1, -0.11), (-3, 0, -12), "post", "unknown"),
        ((1, 2.44, -0.11), (-1, -4, -11), "crossbar", "unknown"),
        ((1, 1, 2), (-2, 0, -11), "rebound", "goal"),
        ((-3.57, 1, -0.064), (14, 1, 9), "post", "unknown"),
        ((5.7, 1, 2.5), (5, 0, -10), "rebound", "miss"),
    ],
)
def test_resolved_frame_and_rebound_segments(target, outgoing, kind, outcome):
    hit = (target[2] + 11) / 22
    launch = (target[0] / hit, (target[1] - 0.11) / hit + 4.905 * hit, 22)
    shot, calibration, _ = _shot(
        launch_mps=launch, impulses=((hit, outgoing),), duration=hit + 0.23, noise=0.15
    )
    flight = reconstruct(shot, calibration, ORIGIN, origin_std_m=0.3)
    assert [event.kind for event in flight.interactions] == [kind]
    impact = flight.interactions[0].sample
    assert impact.timestamp_s == pytest.approx(1 + hit, abs=0.005)
    assert impact.velocity_mps[2] > 0
    assert flight.samples[-1].velocity_mps[2] * outgoing[2] > 0
    assert [s.timestamp_s for s in flight.samples[1:]] == pytest.approx(
        [r.timestamp_s for r in shot.observations]
    )
    shot = _score(flight)
    assert shot.outcome == outcome
    if kind in ("post", "crossbar"):
        assert shot.frame_contact == "possible"
    if outcome in ("goal", "miss"):
        assert shot.flight_time_s == pytest.approx(0.5, abs=0.02)
        assert shot.speed_interval_s[1] < impact.timestamp_s
    elif outgoing[2] < 0:
        assert shot.flight_time_s is None
        assert shot.speed_interval_s[1] == impact.timestamp_s


@pytest.mark.parametrize("pitch", [True, False])
def test_bounce_then_second_supported_contact(pitch):
    if pitch:
        launch = (2, 1.7, 16)
        outgoing = (1.7, 1.45, 13.6)
        last = (1.445, 1.16, 11.56)
        span = 2 * outgoing[1] / 9.81
    else:
        launch = (2, 1.95, 22)
        outgoing = (1.7, 1.72, 18.7)
        last = (-2, 1, -11)
        span = 0.235
    first = 2 * launch[1] / 9.81
    second = first + span
    shot, cam, _ = _shot(
        launch_mps=launch,
        impulses=((first, outgoing), (second, last)),
        duration=second + 0.21,
        noise=0.1,
    )
    flight = reconstruct(shot, cam, ORIGIN, origin_std_m=0.3)
    assert [x.kind for x in flight.interactions] == [
        "ground_bounce",
        "ground_bounce" if pitch else "rebound",
    ]
    assert [x.sample.timestamp_s for x in flight.interactions] == pytest.approx(
        [1 + first, 1 + second], abs=0.005
    )
    assert flight.bounce_s == flight.interactions[0].sample.timestamp_s
    assert flight.samples[-1].timestamp_s == pytest.approx(shot.last_observed_s)
    assert flight.samples[-1].velocity_mps[2] * last[2] > 0
    metrics = _score(flight)
    assert metrics.outcome == "goal"
    assert metrics.curvature_m is None
    assert metrics.flight_time_uncertainty_s > 0


@pytest.mark.parametrize("fixed", [True, False])
def test_joint_covariance_and_unstable_origin(fixed):
    shot, cam, _ = _shot(noise=0.12)
    joint = joint_calibration(cam, [shot.setup], fix_focal=fixed)
    assert joint.status == "estimated"
    cam.solution.pose = joint.pose
    cam.intrinsics = joint.intrinsics
    placement = joint.shots[0]
    kwargs = {
        "radial_k1": joint.radial_k1,
        "origin_std_m": placement.distance_std_m,
        "joint": joint,
    }
    flight = reconstruct(shot, cam, placement.origin_m, **kwargs)
    assert flight.status == "estimated", flight.reason
    assert flight.crossing_uncertainty_m is not None
    assert flight.contact_uncertainty_s > 0
    assert flight == reconstruct(shot, cam, placement.origin_m, **kwargs)
    placement.calibration_covariance[0][0] = -1
    invalid = reconstruct(shot, cam, placement.origin_m, **kwargs)
    assert invalid.reason == "ill_conditioned"
    assert not invalid.samples


def test_opening_focal_is_not_an_independent_metadata_prior():
    shot, calibration, _ = _shot(camera=(7, 2, -18))
    known = reconstruct(shot, calibration, ORIGIN)
    assert known.status == "estimated"
    calibration.intrinsics.method = "goal_geometry"
    derived = reconstruct(shot, calibration, ORIGIN)
    assert (
        derived.reason == "high_uncertainty"
        or derived.speed_std_mps > known.speed_std_mps
    )
