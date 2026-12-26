"""Score a saved distance --joint report against independent placement intervals."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field, TypeAdapter

from strikevision.calibration.distance import estimate_distance
from strikevision.schemas import DistanceReport


class Reference(BaseModel):
    first_frame: int = Field(ge=0)
    last_frame: int = Field(ge=0)
    distance_m: float = Field(gt=0, allow_inf_nan=False)
    diameter_px: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    center_px: tuple[float, float] | None = None


def summarize(errors, unit="m"):
    return {
        "accepted": len(errors),
        f"bias_{unit}": float(np.mean(errors)) if errors else None,
        f"mae_{unit}": float(np.mean(np.abs(errors))) if errors else None,
        f"rmse_{unit}": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
    }


def evaluate(report: DistanceReport, references: list[Reference]):
    joint = report.joint
    if joint is None:
        raise ValueError("Expected a distance --joint report")
    if not references:
        raise ValueError("Expected at least one measured interval")
    calibration = report.calibration
    rows, baseline_errors, joint_errors = [], [], []
    diameter_errors = []
    previous = -1
    matched = set()
    for ref in references:
        if not previous < ref.first_frame <= ref.last_frame:
            raise ValueError("Expected ordered, non-overlapping frame intervals")
        previous = ref.last_frame
        # Never choose the prediction closest to the known distance.
        hits = [
            i
            for i, b in enumerate(joint.observations)
            if ref.first_frame <= b.first_frame <= b.last_frame <= ref.last_frame
        ]
        matched.update(hits)
        row = {**ref.model_dump(exclude_none=True), "observations": len(hits)}
        rows.append(row)
        if len(hits) != 1:
            row["reason"] = "missed" if not hits else "multiple_matches"
            continue
        i = hits[0]
        observation = joint.observations[i]
        if ref.center_px is not None:
            row["center_error_px"] = math.dist(observation.center, ref.center_px)
        if ref.diameter_px is not None and observation.diameter_px is not None:
            row["measured_diameter_px"] = observation.diameter_px
            row["diameter_error_px"] = observation.diameter_px - ref.diameter_px
            diameter_errors.append(row["diameter_error_px"])
        baseline = estimate_distance(
            observation.center,
            calibration.intrinsics,
            calibration.solution,
            ball_diameter_m=report.ball_diameter_m,
        )
        if baseline.distance_m is not None:
            row["goal_only_error_m"] = baseline.distance_m - ref.distance_m
            baseline_errors.append(row["goal_only_error_m"])
        if not joint.shots:
            row["reason"] = joint.reason
            continue
        shot = joint.shots[i]
        if shot.distance_m is None:
            row["reason"] = shot.reason
            continue
        row.update(
            estimated_m=shot.distance_m,
            distance_std_m=shot.distance_std_m,
            error_m=shot.distance_m - ref.distance_m,
        )
        joint_errors.append(row["error_m"])
    scores = {
        "placements": len(rows),
        "unmatched_observations": len(joint.observations) - len(matched),
        "goal_only": summarize(baseline_errors),
        "joint": summarize(joint_errors),
        "results": rows,
    }
    if any(ref.diameter_px is not None for ref in references):
        scores["diameter"] = summarize(diameter_errors, "px")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("references", type=Path)
    args = parser.parse_args()
    report = DistanceReport.model_validate_json(args.report.read_bytes())
    references = TypeAdapter(list[Reference]).validate_json(
        args.references.read_bytes()
    )
    print(json.dumps(evaluate(report, references), indent=2))


if __name__ == "__main__":
    main()
