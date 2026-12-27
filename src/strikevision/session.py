"""Aggregate available shot measurements in goal-relative coordinates."""

from bisect import bisect_right
from collections import Counter, defaultdict
from math import floor, hypot, isclose, isfinite, ulp
from statistics import mean, pstdev
from typing import Literal

from pydantic import BaseModel

from .calibration.pose import GOAL_HEIGHT_M, GOAL_WIDTH_M
from .schemas import Point, ShotMetrics

_PLACEMENT_COLUMNS = 12
_PLACEMENT_ROWS = 4
_DISTANCE_BAND_M = 5
_SPEED_BAND_MPS = 5

Reading = Literal[
    "distance_m",
    "average_speed_mps",
    "peak_speed_mps",
    "spin_rpm",
    "flight_time_s",
    "curvature_m",
]


class ObservationCount(BaseModel):
    valid_count: int
    eligible_count: int


class Measurement(ObservationCount):
    value: float | None


class Outcomes(BaseModel):
    total: int
    goals: int
    misses: int
    unknown: int


class Conversion(ObservationCount):
    """Rate is goals / known outcomes. Coverage is known outcomes / eligible shots."""

    rate: float | None
    coverage: float | None


class Crossing(BaseModel):
    shot_id: int
    placement_m: Point


class PlacementHeatmap(ObservationCount):
    """Crossings include points outside the opening, counted under outside_count.

    The opening grid starts at the bottom left and advances right and then up.
    Interior edges belong to the next column or row, with outer edges inclusive.
    """

    goal_width_m: float
    goal_height_m: float
    counts: list[list[int]]
    outside_count: int
    crossings: list[Crossing]


class OriginCell(BaseModel):
    x_min_m: int
    z_min_m: int
    count: int


class OriginHeatmap(ObservationCount):
    """Ground projection (X, Z), with lower-inclusive 1 m × 1 m cells."""

    cells: list[OriginCell]


class FootPerformance(BaseModel):
    outcomes: Outcomes
    conversion: Conversion
    average_speed_mps: Measurement
    peak_speed_mps: Measurement
    distance_m: Measurement


class FootComparison(ObservationCount):
    """Known attribution count and individual summaries for every attribution."""

    left: FootPerformance
    right: FootPerformance
    unknown: FootPerformance


class OutcomeBand(BaseModel):
    lower: int
    upper: int
    outcomes: Outcomes
    conversion: Conversion


class BandedConversion(ObservationCount):
    """Observed half-open bands and coverage of the underlying measurement."""

    band_width: int
    bands: list[OutcomeBand]


class SessionSummary(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    outcomes: Outcomes
    conversion: Conversion
    average_speed_mps: Measurement
    peak_speed_mps: Measurement
    distance_m: Measurement
    placement_heatmap: PlacementHeatmap
    origin_heatmap: OriginHeatmap
    foot_comparison: FootComparison
    flight_time_s: Measurement
    curvature_m: Measurement
    mean_spin_rpm: Measurement
    max_spin_rpm: Measurement
    conversion_by_distance: BandedConversion
    speed_std_mps: Measurement
    speed_cv: Measurement
    placement_dispersion_m: Measurement
    speed_vs_accuracy: BandedConversion


def _advanced(shot: ShotMetrics) -> bool:
    # Standalone ShotMetrics have no clock metadata. Their producer is
    # responsible for gating, unless it explicitly records a timing limitation.
    if "timing" in shot.reasons or shot.reasons.get("advanced") == "below_60_fps":
        return False
    if not hasattr(shot, "effective_fps"):
        return True
    fps = shot.effective_fps
    return fps is not None and isfinite(fps) and fps >= 60 - 1e-6


def _reading(shot: ShotMetrics, field: Reading) -> float | None:
    value = getattr(shot, field)
    if field in shot.reasons or "timing" in shot.reasons:
        return None
    if value is None or not isfinite(value) or value < 0:
        return None
    if field == "spin_rpm" and "spin" in shot.reasons:
        return None
    if field in ("average_speed_mps", "peak_speed_mps") and shot.speed_interval_s:
        start, stop = shot.speed_interval_s
        if not isfinite(start) or not isfinite(stop) or stop <= start:
            return None
    if field == "peak_speed_mps":
        average = _reading(shot, "average_speed_mps")
        if average is not None and value < average and not isclose(value, average):
            return None
    return value


def _readings(shots: list[ShotMetrics], field: Reading) -> list[float]:
    return [value for shot in shots if (value := _reading(shot, field)) is not None]


def _measurement(value: float | None, count: int, total: int) -> Measurement:
    return Measurement(value=value, valid_count=count, eligible_count=total)


def _outcomes(shots: list[ShotMetrics]) -> Outcomes:
    counts = Counter(shot.outcome for shot in shots)
    return Outcomes(
        total=len(shots),
        goals=counts["goal"],
        misses=counts["miss"],
        unknown=len(shots) - counts["goal"] - counts["miss"],
    )


def _conversion(outcomes: Outcomes) -> Conversion:
    known = outcomes.goals + outcomes.misses
    return Conversion(
        rate=outcomes.goals / known if known else None,
        coverage=known / outcomes.total if outcomes.total else None,
        valid_count=known,
        eligible_count=outcomes.total,
    )


def _placement(
    shots: list[ShotMetrics], width: float, height: float
) -> PlacementHeatmap:
    counts = [[0] * _PLACEMENT_COLUMNS for _ in range(_PLACEMENT_ROWS)]
    crossings = []
    outside = 0
    half_width = width / 2
    cell_width = width / _PLACEMENT_COLUMNS
    x_edges = [
        (column - _PLACEMENT_COLUMNS / 2) * cell_width
        for column in range(1, _PLACEMENT_COLUMNS)
    ]
    y_edges = [row / _PLACEMENT_ROWS * height for row in range(1, _PLACEMENT_ROWS)]
    for shot in shots:
        point = shot.placement_m
        if (
            point is None
            or "placement_m" in shot.reasons
            or not all(map(isfinite, point))
            or any(not isfinite(e) or e < 0 for e in shot.placement_uncertainty_m or ())
        ):
            continue
        crossings.append(Crossing(shot_id=shot.shot_id, placement_m=point))
        x, y = point
        if -half_width <= x <= half_width and 0 <= y <= height:
            # Algebraically equal metric edges can differ by a rounding unit
            # when computed from the left post versus the goal midpoint.
            column = bisect_right(x_edges, x + ulp(width))
            row = bisect_right(y_edges, y + ulp(height))
            counts[row][column] += 1
        else:
            outside += 1
    return PlacementHeatmap(
        goal_width_m=width,
        goal_height_m=height,
        counts=counts,
        outside_count=outside,
        crossings=crossings,
        valid_count=len(crossings),
        eligible_count=len(shots),
    )


def _origin(shots: list[ShotMetrics]) -> OriginHeatmap:
    counts = Counter(
        (floor(origin[0]), floor(origin[2]))
        for shot in shots
        if (origin := shot.origin_m) is not None and all(map(isfinite, origin))
    )
    cells = [
        OriginCell(x_min_m=x, z_min_m=z, count=count)
        for (x, z), count in sorted(counts.items())
    ]
    return OriginHeatmap(
        cells=cells, valid_count=counts.total(), eligible_count=len(shots)
    )


def _foot_performance(shots: list[ShotMetrics]) -> FootPerformance:
    total = len(shots)
    outcomes = _outcomes(shots)
    speeds = _readings(shots, "average_speed_mps")
    advanced = [shot for shot in shots if _advanced(shot)]
    peaks = _readings(advanced, "peak_speed_mps")
    distances = _readings(shots, "distance_m")
    return FootPerformance(
        outcomes=outcomes,
        conversion=_conversion(outcomes),
        average_speed_mps=_measurement(
            mean(speeds) if speeds else None, len(speeds), total
        ),
        peak_speed_mps=_measurement(
            max(peaks, default=None), len(peaks), len(advanced)
        ),
        distance_m=_measurement(
            mean(distances) if distances else None, len(distances), total
        ),
    )


def _foot_comparison(shots: list[ShotMetrics]) -> FootComparison:
    groups = defaultdict(list)
    for shot in shots:
        groups[shot.foot if shot.foot in ("left", "right") else "unknown"].append(shot)
    return FootComparison(
        left=_foot_performance(groups["left"]),
        right=_foot_performance(groups["right"]),
        unknown=_foot_performance(groups["unknown"]),
        valid_count=len(groups["left"]) + len(groups["right"]),
        eligible_count=len(shots),
    )


def _bands(shots: list[ShotMetrics], field: Reading, width: int) -> BandedConversion:
    groups = defaultdict(list)
    for shot in shots:
        value = _reading(shot, field)
        if value is not None:
            groups[floor(value / width) * width].append(shot)
    bands = []
    for lower, group in sorted(groups.items()):
        outcomes = _outcomes(group)
        bands.append(
            OutcomeBand(
                lower=lower,
                upper=lower + width,
                outcomes=outcomes,
                conversion=_conversion(outcomes),
            )
        )
    return BandedConversion(
        band_width=width,
        bands=bands,
        valid_count=sum(band.outcomes.total for band in bands),
        eligible_count=len(shots),
    )


def summarize(
    shots: list[ShotMetrics],
    *,
    goal_width_m: float = GOAL_WIDTH_M,
    goal_height_m: float = GOAL_HEIGHT_M,
) -> SessionSummary:
    """Summarize all shots and include measurement coverage for each statistic.

    Use 5 m distance bands and 5 m/s shot-average speed bands. Speed consistency
    uses population standard deviation and its ratio to the mean. Placement
    dispersion is RMS distance from the centroid of all observed crossings.
    Advanced readings require an eligible capture rate when supplied. Standalone
    shot producers must gate their own readings and supply only validated spin.
    """
    if not all(
        isfinite(value) and value > 0 for value in (goal_width_m, goal_height_m)
    ):
        raise ValueError("Expected positive finite goal dimensions")

    total = len(shots)
    outcomes = _outcomes(shots)
    speeds = _readings(shots, "average_speed_mps")
    advanced = [shot for shot in shots if _advanced(shot)]
    peaks = _readings(advanced, "peak_speed_mps")
    distances = _readings(shots, "distance_m")
    spins = _readings(advanced, "spin_rpm")
    durations = _readings(shots, "flight_time_s")
    curves = _readings(advanced, "curvature_m")
    average = mean(speeds) if speeds else None
    speed_std = pstdev(speeds) if speeds else None
    speed_cv = speed_std / average if average and speed_std is not None else None
    placement = _placement(shots, goal_width_m, goal_height_m)
    dispersion = None
    if placement.crossings:
        xs, ys = zip(
            *(crossing.placement_m for crossing in placement.crossings), strict=True
        )
        dispersion = hypot(pstdev(xs), pstdev(ys))
    return SessionSummary(
        outcomes=outcomes,
        conversion=_conversion(outcomes),
        average_speed_mps=_measurement(average, len(speeds), total),
        peak_speed_mps=_measurement(
            max(peaks, default=None), len(peaks), len(advanced)
        ),
        distance_m=_measurement(
            mean(distances) if distances else None, len(distances), total
        ),
        placement_heatmap=placement,
        origin_heatmap=_origin(shots),
        foot_comparison=_foot_comparison(shots),
        flight_time_s=_measurement(
            mean(durations) if durations else None, len(durations), total
        ),
        curvature_m=_measurement(
            mean(curves) if curves else None, len(curves), len(advanced)
        ),
        mean_spin_rpm=_measurement(
            mean(spins) if spins else None, len(spins), len(advanced)
        ),
        max_spin_rpm=_measurement(max(spins, default=None), len(spins), len(advanced)),
        conversion_by_distance=_bands(shots, "distance_m", _DISTANCE_BAND_M),
        speed_std_mps=_measurement(speed_std, len(speeds), total),
        speed_cv=_measurement(speed_cv, len(speeds), total),
        placement_dispersion_m=_measurement(dispersion, placement.valid_count, total),
        speed_vs_accuracy=_bands(shots, "average_speed_mps", _SPEED_BAND_MPS),
    )
