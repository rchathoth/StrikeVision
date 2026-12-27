"""Replay one detected session under controlled equipment and observation errors."""

import argparse
import json
from pathlib import Path

import numpy as np
from evaluate_session import Reference, evaluate
from pydantic import TypeAdapter

from strikevision.calibration.joint import joint_calibration
from strikevision.calibration.pose import estimate_pose
from strikevision.schemas import DistanceReport, Opening, UnavailableIntrinsics


def replay(
    original,
    references,
    *,
    goal_scale=1,
    ball_scale=1,
    size_scale=1,
    focal_scale=1,
    jitter=0,
    outlier=None,
):
    """Perturb inputs only. The reference labels are used after fitting."""
    report = original.model_copy(deep=True)
    calibration = report.calibration
    k = calibration.intrinsics
    calibration.goal_width_m *= goal_scale
    calibration.goal_height_m *= goal_scale
    report.ball_diameter_m *= ball_scale
    if focal_scale is None:
        calibration.intrinsics = UnavailableIntrinsics(reason="missing_35mm_equivalent")
        calibration = calibration.model_copy(
            update={"image_width": k.width, "image_height": k.height}
        )
        report.calibration = calibration
    elif focal_scale != 1:
        matrix = np.array(k.matrix)
        matrix[0, 0] *= focal_scale
        matrix[1, 1] *= focal_scale
        k.matrix = tuple(map(tuple, matrix))
    rng = np.random.default_rng(152)
    if jitter:
        corners = np.array(calibration.opening.polygon()) + rng.normal(
            0, jitter, (4, 2)
        )
        calibration.opening = Opening.from_polygon(corners)
    calibration.solution = estimate_pose(
        calibration.opening,
        calibration.intrinsics,
        goal_width_m=calibration.goal_width_m,
        goal_height_m=calibration.goal_height_m,
    )
    observations = report.joint.observations
    for i, ball in enumerate(observations):
        if jitter:
            ball.center = tuple(np.array(ball.center) + rng.normal(0, jitter, 2))
        if ball.diameter_px is not None:
            ball.diameter_px *= 1.65 if i == outlier else size_scale
    report.joint = joint_calibration(
        calibration, observations, ball_diameter_m=report.ball_diameter_m
    )
    metrics = evaluate(report, references)
    return {
        "total": metrics["placements"],
        **metrics["joint"],
        "reason": report.joint.reason,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("references", type=Path)
    args = parser.parse_args()
    report = DistanceReport.model_validate_json(args.report.read_bytes())
    references = TypeAdapter(list[Reference]).validate_json(
        args.references.read_bytes()
    )
    if not (
        report.joint
        and report.calibration.opening
        and report.calibration.intrinsics.matrix
    ):
        raise ValueError(
            "Supply a joint report with a detected opening and initial intrinsics"
        )
    cases = {
        "control": {},
        "missing_focal": {"focal_scale": None},
        "jitter_1px": {"jitter": 1},
    }
    for name in ("goal_scale", "ball_scale", "size_scale", "focal_scale"):
        for scale in (0.5, 1.5) if name == "focal_scale" else (0.975, 1.025):
            cases[f"{name}_{scale}"] = {name: scale}
    for index, ball in enumerate(report.joint.observations):
        if ball.diameter_px:
            cases[f"outlier_{index}"] = {"outlier": index}
    print(
        json.dumps(
            {key: replay(report, references, **args) for key, args in cases.items()},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
