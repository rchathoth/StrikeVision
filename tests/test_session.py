from math import sqrt

import pytest

from strikevision.schemas import ShotMetrics
from strikevision.session import SessionSummary, summarize


def test_session_summary_uses_metric_specific_counts():
    shots = [
        ShotMetrics(
            shot_id=1,
            distance_m=10,
            average_speed_mps=10,
            peak_speed_mps=18,
            spin_rpm=400,
            foot="left",
            outcome="goal",
        ),
        ShotMetrics(
            shot_id=2,
            distance_m=14.9,
            average_speed_mps=20,
            peak_speed_mps=30,
            foot="right",
            outcome="miss",
        ),
        ShotMetrics(
            shot_id=3,
            distance_m=15,
            average_speed_mps=10,
            spin_rpm=800,
            foot="left",
        ),
        ShotMetrics(shot_id=4, outcome="goal"),
        ShotMetrics(shot_id=5),
    ]
    result = summarize(shots)
    assert result.outcomes.model_dump() == {
        "total": 5,
        "goals": 2,
        "misses": 1,
        "unknown": 2,
    }
    assert result.conversion.rate == pytest.approx(2 / 3)
    assert result.conversion.coverage == 0.6
    assert (result.conversion.valid_count, result.conversion.eligible_count) == (3, 5)
    assert result.average_speed_mps.value == pytest.approx(40 / 3)
    assert result.peak_speed_mps.value == 30
    assert result.distance_m.value == pytest.approx(39.9 / 3)
    assert result.speed_std_mps.value == pytest.approx(sqrt(200) / 3)
    assert result.speed_cv.value == pytest.approx(sqrt(200) / 40)
    assert result.mean_spin_rpm.value == 600
    assert result.max_spin_rpm.value == 800
    for metric, count in [
        (result.average_speed_mps, 3),
        (result.peak_speed_mps, 2),
        (result.distance_m, 3),
        (result.speed_std_mps, 3),
        (result.speed_cv, 3),
        (result.mean_spin_rpm, 2),
        (result.max_spin_rpm, 2),
    ]:
        assert (metric.valid_count, metric.eligible_count) == (count, 5)

    feet = result.foot_comparison
    assert (feet.valid_count, feet.eligible_count) == (3, 5)
    assert (feet.left.conversion.rate, feet.left.conversion.coverage) == (1, 0.5)
    assert feet.left.average_speed_mps.value == 10
    assert feet.left.peak_speed_mps.valid_count == 1
    assert feet.left.distance_m.value == pytest.approx(12.5)
    assert (feet.right.conversion.rate, feet.right.conversion.coverage) == (0, 1)
    assert feet.right.peak_speed_mps.value == 30
    assert (feet.unknown.conversion.rate, feet.unknown.conversion.coverage) == (1, 0.5)
    assert feet.unknown.average_speed_mps.value is None
    assert feet.unknown.average_speed_mps.eligible_count == 2

    distance = result.conversion_by_distance
    speed = result.speed_vs_accuracy
    assert (distance.valid_count, distance.eligible_count) == (3, 5)
    assert (speed.valid_count, speed.eligible_count) == (3, 5)
    assert distance.band_width == speed.band_width == 5
    assert [(band.lower, band.upper) for band in distance.bands] == [(10, 15), (15, 20)]
    assert [(band.lower, band.upper) for band in speed.bands] == [(10, 15), (20, 25)]
    assert [
        (band.conversion.rate, band.conversion.coverage) for band in distance.bands
    ] == [
        (0.5, 1),
        (None, 0),
    ]
    assert [
        (band.conversion.rate, band.conversion.coverage) for band in speed.bands
    ] == [
        (1, 0.5),
        (0, 1),
    ]
    assert SessionSummary.model_validate_json(result.model_dump_json()) == result


def test_heatmaps_keep_crossings_and_bin_in_goal_coordinates():
    shots = [
        ShotMetrics(shot_id=1, placement_m=(-6, 0), origin_m=(-0.1, 0, -11)),
        ShotMetrics(shot_id=2, placement_m=(6, 4), origin_m=(-1, 0, -10.1)),
        ShotMetrics(shot_id=3, placement_m=(1, 1), origin_m=(1, 0.11, -10)),
        ShotMetrics(shot_id=4, placement_m=(6.1, 4), outcome="miss"),
        ShotMetrics(shot_id=5, placement_m=(0, -0.01)),
        ShotMetrics(shot_id=6),
    ]
    result = summarize(shots, goal_width_m=12, goal_height_m=4)
    heatmap = result.placement_heatmap
    assert len(heatmap.counts) == 4
    assert all(len(row) == 12 for row in heatmap.counts)
    assert heatmap.counts[0][0] == heatmap.counts[3][11] == heatmap.counts[1][7] == 1
    assert sum(map(sum, heatmap.counts)) == 3
    assert heatmap.outside_count == 2
    assert (heatmap.valid_count, heatmap.eligible_count) == (5, 6)
    assert [crossing.shot_id for crossing in heatmap.crossings] == [1, 2, 3, 4, 5]
    assert [crossing.placement_m for crossing in heatmap.crossings] == [
        shot.placement_m for shot in shots[:-1]
    ]
    origin = result.origin_heatmap
    assert (origin.valid_count, origin.eligible_count) == (3, 6)
    assert [(cell.x_min_m, cell.z_min_m, cell.count) for cell in origin.cells] == [
        (-1, -11, 2),
        (1, -10, 1),
    ]


def test_placement_dispersion_uses_all_valid_crossings():
    result = summarize(
        [
            ShotMetrics(shot_id=1, placement_m=(0, 0)),
            ShotMetrics(shot_id=2, placement_m=(6, 8)),
        ]
    )
    assert result.placement_dispersion_m.value == 5
    assert (
        result.placement_dispersion_m.valid_count,
        result.placement_dispersion_m.eligible_count,
    ) == (
        2,
        2,
    )
    assert result.placement_heatmap.outside_count == 1


@pytest.mark.parametrize("shots", [[], [ShotMetrics(shot_id=1)]])
def test_summary_reports_unavailable_numbers_when_shots_have_no_measurements(shots):
    result = summarize(shots)
    assert result.outcomes.total == result.outcomes.unknown == len(shots)
    assert result.conversion.rate is None
    assert result.conversion.coverage == (0 if shots else None)
    assert result.foot_comparison.left.conversion.coverage is None
    for metric in [
        result.average_speed_mps,
        result.peak_speed_mps,
        result.distance_m,
        result.mean_spin_rpm,
        result.max_spin_rpm,
        result.speed_std_mps,
        result.speed_cv,
        result.placement_dispersion_m,
    ]:
        assert metric.value is None
        assert (metric.valid_count, metric.eligible_count) == (0, len(shots))
    assert result.placement_heatmap.crossings == []
    assert result.origin_heatmap.cells == []
    assert result.conversion_by_distance.bands == result.speed_vs_accuracy.bands == []
    assert result.placement_heatmap.goal_width_m == 7.32
    assert result.placement_heatmap.goal_height_m == 2.44


def test_session_excludes_nonfinite_negative_readings_but_preserves_measured_zero():
    result = summarize(
        [
            ShotMetrics(
                shot_id=1,
                distance_m=-1,
                placement_m=(float("nan"), 0),
                origin_m=(float("inf"), 0, -5),
            ),
            ShotMetrics(shot_id=2, average_speed_mps=float("inf"), peak_speed_mps=-1),
            ShotMetrics(shot_id=3, distance_m=0, average_speed_mps=0, spin_rpm=0),
        ]
    )
    assert (
        result.average_speed_mps.value
        == result.distance_m.value
        == result.mean_spin_rpm.value
        == 0
    )
    assert result.average_speed_mps.valid_count == result.distance_m.valid_count == 1
    assert result.speed_std_mps.value == 0
    assert result.speed_cv.value is None
    assert result.peak_speed_mps.value is None
    assert (
        result.placement_heatmap.valid_count == result.origin_heatmap.valid_count == 0
    )
    assert (
        result.speed_vs_accuracy.bands[0].lower
        == result.conversion_by_distance.bands[0].lower
        == 0
    )


@pytest.mark.parametrize(
    "width,height", [(0, 4), (12, -1), (float("inf"), 4), (12, float("nan"))]
)
def test_summary_rejects_nonphysical_goal_dimensions(width, height):
    with pytest.raises(ValueError, match="goal dimensions"):
        summarize([], goal_width_m=width, goal_height_m=height)


def test_advanced_denominators_follow_capture_rate_per_shot_and_foot():
    class TimedShot(ShotMetrics):
        effective_fps: float | None

    rates = [None, 25, 30, 59.94, 60, 120]
    shots = [
        TimedShot(
            shot_id=i,
            effective_fps=fps,
            foot="right" if i % 2 else "left",
            peak_speed_mps=32 - i,
            curvature_m=i,
            spin_rpm=400,
            reasons={"spin": "not_independently_validated"},
        )
        for i, fps in enumerate(rates)
    ]
    result = summarize(shots)
    assert result.outcomes.total == result.outcomes.unknown == len(rates)
    assert result.conversion.eligible_count == len(rates)
    assert result.foot_comparison.eligible_count == len(rates)
    assert result.average_speed_mps.eligible_count == len(rates)
    assert result.peak_speed_mps.value == 28
    assert result.curvature_m.value == 4.5
    for metric in (result.peak_speed_mps, result.curvature_m):
        assert (metric.valid_count, metric.eligible_count) == (2, 2)
    for metric in (result.mean_spin_rpm, result.max_spin_rpm):
        assert (metric.value, metric.valid_count, metric.eligible_count) == (None, 0, 2)
    for foot in (result.foot_comparison.left, result.foot_comparison.right):
        assert foot.peak_speed_mps.eligible_count == 1
        assert foot.average_speed_mps.eligible_count == 3


def test_invalid_speed_evidence_excluded_from_bands_and_per_foot():
    result = summarize(
        [
            ShotMetrics(
                shot_id=1, average_speed_mps=20, peak_speed_mps=15, foot="left"
            ),
            ShotMetrics(
                shot_id=2,
                average_speed_mps=25,
                peak_speed_mps=35,
                foot="left",
                speed_interval_s=(1, 0),
            ),
            ShotMetrics(
                shot_id=3,
                average_speed_mps=10,
                speed_interval_s=(0, float("nan")),
                outcome="goal",
            ),
            ShotMetrics(
                shot_id=4,
                average_speed_mps=25,
                reasons={"advanced": "below_60_fps"},
                peak_speed_mps=30,
            ),
        ]
    )
    assert result.conversion.valid_count == 1
    assert result.average_speed_mps.value == 22.5
    assert result.speed_vs_accuracy.valid_count == 2
    assert [b.lower for b in result.speed_vs_accuracy.bands] == [20, 25]
    assert result.peak_speed_mps.valid_count == 0
    assert result.peak_speed_mps.eligible_count == 3
    assert result.foot_comparison.left.average_speed_mps.value == 20
    assert result.foot_comparison.left.peak_speed_mps.value is None


@pytest.mark.parametrize("width,height", [(7.32, 2.44), (5.5, 1.7)])
def test_computed_decimal_cell_edges_assign_one_crossing_to_each_cell(width, height):
    shots = [
        ShotMetrics(
            shot_id=12 * y + x,
            placement_m=(-width / 2 + x * width / 12, y * height / 4),
        )
        for y in range(4)
        for x in range(12)
    ]
    grid = summarize(shots, goal_width_m=width, goal_height_m=height).placement_heatmap
    assert grid.counts == [[1] * 12 for _ in range(4)]
    assert [c.placement_m for c in grid.crossings] == [s.placement_m for s in shots]
    # A genuine position just below the center divider stays in the left cell.
    assert (
        summarize(
            [ShotMetrics(shot_id=1, placement_m=(-1e-10, 0))]
        ).placement_heatmap.counts[0][5]
        == 1
    )


def test_explicit_unavailability_excludes_stale_readings_without_hiding_other_metrics():
    result = summarize(
        [
            ShotMetrics(
                shot_id=1,
                average_speed_mps=19,
                distance_m=11,
                placement_m=(1, 1),
                reasons={
                    "placement_m": "uncertain_placement",
                    "distance_m": "high_uncertainty",
                },
            ),
            ShotMetrics(
                shot_id=2,
                average_speed_mps=25,
                flight_time_s=0.4,
                reasons={"timing": "unknown_capture_rate"},
            ),
            ShotMetrics(
                shot_id=3, placement_m=(1, 1), placement_uncertainty_m=(float("nan"), 0)
            ),
        ]
    )
    assert result.placement_heatmap.valid_count == result.distance_m.valid_count == 0
    assert result.conversion_by_distance.valid_count == 0
    assert result.average_speed_mps.value == 19
    assert result.speed_vs_accuracy.valid_count == 1
    assert result.flight_time_s.value is None
