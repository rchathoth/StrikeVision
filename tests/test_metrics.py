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
