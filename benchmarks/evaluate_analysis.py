"""Evaluate an analysis report against independent contact and optional metric labels."""

import argparse
import json
from math import dist, isfinite
from pathlib import Path
from statistics import mean
from typing import Annotated, Literal

from evaluate_segmentation import match_contact_indices
from pydantic import BaseModel, Field, FiniteFloat, TypeAdapter

from strikevision.workflows.analysis import AnalysisReport

_TOLERANCE_S = 0.08
_NUMERIC_FIELDS = (
    "distance_m",
    "average_speed_mps",
    "peak_speed_mps",
    "flight_time_s",
    "curvature_m",
    "placement_m",
)

Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Reference(BaseModel):
    """Contact time is required. Missing and null metric labels are ignored."""

    shot_id: int | None = None
    contact_s: FiniteFloat
    outcome: Literal["goal", "miss", "unknown"] | None = None
    foot: Literal["left", "right", "unknown"] | None = None
    distance_m: Nonnegative | None = None
    average_speed_mps: Nonnegative | None = None
    peak_speed_mps: Nonnegative | None = None
    flight_time_s: Nonnegative | None = None
    curvature_m: Nonnegative | None = None
    placement_m: tuple[FiniteFloat, FiniteFloat] | None = None


def _known(label) -> bool:
    return label is not None and label != "unknown"


def _category(field, truth, paired):
    eligible = sum(_known(getattr(row, field)) for row in truth)
    results = [
        label == prediction
        for reference, shot in paired
        if _known(label := getattr(reference, field))
        and _known(prediction := getattr(shot, field))
    ]
    correct = sum(results)
    return {
        "eligible_count": eligible,
        "resolved_count": len(results),
        "correct_count": correct,
        "coverage": len(results) / eligible if eligible else None,
        "accuracy": correct / len(results) if results else None,
    }


def _abstention(truth, paired):
    expected = sum(row.outcome == "unknown" for row in truth)
    actual = [
        shot.outcome for reference, shot in paired if reference.outcome == "unknown"
    ]
    abstained = actual.count("unknown")
    return {
        "eligible_count": expected,
        "matched_count": len(actual),
        "abstained_count": abstained,
        "asserted_count": len(actual) - abstained,
        "abstention_rate": abstained / len(actual) if actual else None,
    }


def _numeric(field, truth, paired):
    eligible = sum(getattr(row, field) is not None for row in truth)
    errors = []
    for reference, shot in paired:
        label, prediction = getattr(reference, field), getattr(shot, field)
        if label is not None and prediction is not None:
            errors.append(
                dist(label, prediction)
                if field == "placement_m"
                else abs(label - prediction)
            )
    return {
        "eligible_count": eligible,
        "valid_count": len(errors),
        "coverage": len(errors) / eligible if eligible else None,
        "mae": mean(errors) if errors else None,
    }


def _bounds(field, truth, pairs):
    """Compare truth with reported intervals, retaining unmatched labels in coverage."""
    eligible = sum(getattr(row, field) is not None for row in truth)
    checks = []
    for reference, shot in pairs:
        actual, estimate = getattr(reference, field), getattr(shot, field)
        if actual is None or estimate is None:
            continue
        if field == "contact_s":
            start, stop = shot.contact_interval_s
            if isfinite(start) and isfinite(stop) and start <= stop:
                checks.append(start <= actual <= stop)
        elif field == "placement_m":
            bounds = shot.placement_uncertainty_m
            if bounds and all(isfinite(v) and v >= 0 for v in bounds):
                checks.append(
                    all(
                        abs(x - y) <= b
                        for x, y, b in zip(actual, estimate, bounds, strict=True)
                    )
                )
        else:
            error = (
                shot.distance_std_m
                if field == "distance_m"
                else shot.flight_time_uncertainty_s
            )
            if error is not None and isfinite(error) and error >= 0:
                checks.append(
                    abs(actual - estimate)
                    <= (2 * error if field == "distance_m" else error)
                )
    return {
        "eligible_count": eligible,
        "valid_count": len(checks),
        "coverage": len(checks) / eligible if eligible else None,
        "within_count": sum(checks),
        "within_rate": mean(checks) if checks else None,
    }


def evaluate(
    truth: list[Reference],
    report: AnalysisReport,
    tolerance_s: float = _TOLERANCE_S,
) -> dict:
    """Score time-matched shots.

    Coverage uses every applicable truth label, including unmatched shots.
    Errors and accuracy use paired values only. Placement MAE is mean
    Euclidean error in goal-plane metres. Explicit unknown outcomes test
    abstention among matched shots and are excluded from known-label accuracy.
    """
    predictions = [
        Reference.model_validate(shot, from_attributes=True) for shot in report.shots
    ]
    indices = match_contact_indices(
        [row.contact_s for row in truth],
        [row.contact_s for row in predictions],
        tolerance_s,
    )
    paired = [(truth[i], predictions[j]) for i, j in indices]
    observations = [(truth[i], report.shots[j]) for i, j in indices]
    timing = [
        1000 * (shot.contact_s - reference.contact_s) for reference, shot in paired
    ]
    return {
        "tolerance_s": tolerance_s,
        "contacts": {
            "true_positives": len(paired),
            "false_positives": len(predictions) - len(paired),
            "false_negatives": len(truth) - len(paired),
            "timing_bias_ms": mean(timing) if timing else None,
            "timing_mae_ms": mean(map(abs, timing)) if timing else None,
        },
        "outcome": _category("outcome", truth, paired),
        "unknown_outcome": _abstention(truth, paired),
        "foot": _category("foot", truth, paired),
        "numeric": {field: _numeric(field, truth, paired) for field in _NUMERIC_FIELDS},
        "uncertainty": {
            field: _bounds(field, truth, observations)
            for field in ("contact_s", "distance_m", "flight_time_s", "placement_m")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--tolerance-s", type=float, default=_TOLERANCE_S)
    args = parser.parse_args()
    try:
        truth = TypeAdapter(list[Reference]).validate_json(args.truth.read_bytes())
        analysis = AnalysisReport.model_validate_json(args.analysis.read_bytes())
        result = evaluate(truth, analysis, args.tolerance_s)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
