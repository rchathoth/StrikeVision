import pytest

from strikevision.metrics import measure_flight
from strikevision.schemas import ShotMetrics
from strikevision.trajectory import FlightSample, Trajectory


def _measure(z, *, x=0, y=1, fps=60, width=7.32, error=0.01, gap=0):
    samples = [
        FlightSample(
            timestamp_s=i / fps + (gap if depth >= 0 else 0),
            position_m=(x, y, depth),
            velocity_mps=(0, 0, 18),
            uncertainty_m=error,
        )
        for i, depth in enumerate(z)
    ]
    metrics = ShotMetrics(shot_id=1)
    measure_flight(
        metrics,
        Trajectory(status="estimated", samples=samples),
        fps=fps,
        goal_width_m=width,
        goal_height_m=2.44,
        ball_diameter_m=0.22,
    )
    return metrics


def test_crossing_interpolates_and_stops_before_rebound():
    shot = _measure([-0.75, -0.45, -0.15, 0.15, -0.5])
    assert shot.outcome == "goal"
    assert shot.placement_m == (0, 1)
    assert shot.flight_time_s == pytest.approx(2.5 / 60)
    assert shot.average_speed_mps == pytest.approx(18)
    assert shot.peak_speed_mps == 18


@pytest.mark.parametrize(
    "depths",
    [
        [-1, -0.4, -0.2],
        [-1, -0.2, 0.05],
        [-1, -0.2, 0.05, -0.4, 0.5],
        [-1, -0.3, 0.12],
    ],
)
def test_missing_clearance_is_never_a_miss(depths):
    assert _measure(depths).outcome == "unknown"


@pytest.mark.parametrize(
    ("x", "y", "outcome"),
    [
        (0, 0.11, "goal"),
        (3.2, 1, "goal"),
        (-4, 1, "miss"),
        (0, 3, "miss"),
        (3.6, 1, "unknown"),
        (1, 2.4, "unknown"),
    ],
)
def test_post_and_crossbar_uncertainty(x, y, outcome):
    shot = _measure([-0.6, -0.3, 0.1, 0.5], x=x, y=y)
    assert shot.outcome == outcome
    assert (shot.frame_contact == "possible") == (outcome == "unknown")


def test_geometry_timing_and_confidence_gates():
    path = [-0.8, -0.2, 0.4, 0.9]
    shot = _measure(path, x=3, width=5, fps=30)
    assert shot.outcome == "miss"
    assert shot.peak_speed_mps is None
    assert shot.average_speed_mps == pytest.approx(18)
    assert _measure(path, x=3.35, error=0.4).outcome == "unknown"
    assert _measure(path, gap=0.1).flight_time_s is None


def test_swept_sphere_accounts_for_oblique_passage():
    # Along X = c + Z the extremal rightmost point at the plane is
    # c + sqrt(2)*r. Padding X by r throughout the whole diameter would
    # incorrectly put a clear ball against the right post.
    import numpy as np

    from strikevision.metrics import _crossing

    for x, outcome in [(3.48, "goal"), (3.53, "unknown"), (3.84, "miss")]:
        xyz = np.array([[x - 0.4, 0.8, -0.4], [x + 0.4, 0.8, 0.4]])
        result = ShotMetrics(shot_id=1)
        _crossing(
            np.array([0, 0.04]), xyz, np.zeros_like(xyz), result, 7.32, 2.44, 0.11
        )
        assert result.outcome == outcome
        assert result.placement_m == pytest.approx((x, 0.8))


def test_center_time_and_placement_uncertainty_cover_adjacent_frames():
    shot = _measure([-0.8, -0.2, -0.02, 0.01, 0.15, 0.5], error=0.1)
    assert shot.outcome == "goal"
    assert shot.placement_uncertainty_m == pytest.approx((0.1, 0.1))
    assert shot.flight_time_uncertainty_s > 0.5 / 60
    assert shot.flight_time_s == pytest.approx((2 + 2 / 3) / 60)


@pytest.mark.parametrize("failure", ["speed", "height", "error", "gap"])
def test_metric_evidence_does_not_invent_crossing(failure):
    kwargs = {
        "speed": {"fps": 25},
        "height": {"y": -1},
        "error": {"error": -0.1},
        "gap": {"gap": 0.2},
    }
    shot = _measure([-0.9, -0.6, -0.3, 0.3, 0.6], **kwargs[failure])
    assert shot.outcome == "unknown"
    assert shot.placement_m is None
    assert shot.flight_time_s is None
    if failure == "gap":
        assert shot.speed_interval_s == pytest.approx((0, 2 / 60))
        assert shot.average_speed_mps == pytest.approx(18)
    else:
        assert shot.speed_interval_s is None
        assert shot.average_speed_mps is None


def test_inferred_reversal_without_measured_clearance_is_not_a_goal():
    from strikevision.trajectory import Interaction

    def sample(t, z):
        return FlightSample(
            timestamp_s=t,
            position_m=(0, 1, z),
            velocity_mps=(0, 0, 12),
            uncertainty_m=0.005,
        )

    flight = Trajectory(
        status="estimated",
        samples=[sample(0, -0.3), sample(0.05, 0.05), sample(0.075, -0.15)],
        interactions=[Interaction(kind="rebound", sample=sample(0.04, 0.18))],
    )
    result = ShotMetrics(shot_id=1)
    measure_flight(
        result,
        flight,
        fps=60,
        goal_width_m=7.32,
        goal_height_m=2.44,
        ball_diameter_m=0.22,
    )
    assert result.outcome == "unknown"
    assert result.reasons["outcome"] == "whole_ball_not_observed"
    assert result.flight_time_s == pytest.approx(0.025)


@pytest.mark.parametrize("fps", [None, float("nan"), float("inf"), 0])
def test_invalid_rate_never_enables_timing(fps):
    result = ShotMetrics(shot_id=1)
    measure_flight(
        result,
        Trajectory(status="estimated"),
        fps=fps,
        goal_width_m=7.32,
        goal_height_m=2.44,
        ball_diameter_m=0.22,
    )
    assert result.reasons == {"timing": "unknown_capture_rate"}
