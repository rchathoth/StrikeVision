"""Run the stationary synthetic camera grid and save per-camera reports."""

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from evaluate_session import Reference, evaluate, summarize
from pydantic import TypeAdapter
from render_session import DEFAULT, HEIGHT, WIDTH, Camera, project, write_session

from strikevision.calibration.joint import joint_calibration
from strikevision.calibration.pose import estimate_pose, goal_points
from strikevision.schemas import (
    DistanceReport,
    EstimatedIntrinsics,
    Opening,
    StationaryBall,
)

HEIGHTS = (0.75, 2, 3.5)
ANGLES = (0, 15, 30)
FOCALS = (800, 950, 1100)
RANGE_M = 30


def grid():
    for height, angle, focal in product(HEIGHTS, ANGLES, FOCALS):
        yield (
            f"h{height}-a{angle}-f{focal}",
            Camera.orbit(RANGE_M, height, angle, focal),
        )


def run(args, name, camera):
    from strikevision.workflows.distance import shooting_distance

    path = args.output / name
    clip = path / "session.mov"
    write_session(clip, args.texture, camera=camera)
    report = shooting_distance(
        clip,
        args.model,
        joint=True,
        tile_size=720,
        confidence=0.075,
        size=960,
        debug=path / "run",
    )
    references = TypeAdapter(list[Reference]).validate_json(
        clip.with_suffix(".json").read_bytes()
    )
    scores = evaluate(report, references)
    (path / "scored.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(name, scores["joint"], report.joint.reason, flush=True)


def replace_measurements(observations, refs, *, centers=False, diameters=False):
    """Swap only existing measurements, retaining gaps in diameter coverage."""
    balls = []
    for ball in observations:
        ref = next(
            (
                r
                for r in refs
                if r.first_frame <= ball.first_frame <= ball.last_frame <= r.last_frame
            ),
            None,
        )
        b = ball.model_copy()
        if ref and centers:
            b.center = ref.center_px
        if ref and diameters and b.diameter_px is not None:
            b.diameter_px = ref.diameter_px
        balls.append(b)
    return balls


def refit(
    report,
    refs,
    *,
    scale=1,
    fix_focal=False,
    centers=False,
    diameters=False,
    corners=None,
):
    """Diagnostic replay only. Keep rendered labels out of the end-to-end run."""
    calibration = report.calibration.model_copy(deep=True)
    if scale != 1:
        matrix = np.array(calibration.intrinsics.matrix)
        matrix[0, 0] *= scale
        matrix[1, 1] *= scale
        calibration.intrinsics = EstimatedIntrinsics(
            width=calibration.intrinsics.width,
            height=calibration.intrinsics.height,
            matrix=matrix,
        )
    if corners is not None:
        calibration.opening = Opening.from_polygon(corners)
        calibration.corner_jitter_px = 0
        calibration.goal_status = "candidate"
    if scale != 1 or corners is not None:
        calibration.solution = estimate_pose(
            calibration.opening, calibration.intrinsics
        )
    if corners is None:
        balls = replace_measurements(
            report.joint.observations, refs, centers=centers, diameters=diameters
        )
    else:
        balls = [
            StationaryBall(
                first_frame=r.first_frame,
                last_frame=r.last_frame,
                center=r.center_px,
                diameter_px=r.diameter_px,
            )
            for r in refs
        ]
    joint = joint_calibration(
        calibration, balls, ball_diameter_m=report.ball_diameter_m, fix_focal=fix_focal
    )
    replay = report.model_copy(update={"calibration": calibration, "joint": joint})
    return evaluate(replay, refs)["results"]


def camera_scores(path, camera):
    report = DistanceReport.model_validate_json(
        (path / "run/distance.json").read_bytes()
    )
    refs = TypeAdapter(list[Reference]).validate_json(
        (path / "session.json").read_bytes()
    )
    scores = evaluate(report, refs)
    joint = report.joint
    calibration = report.calibration
    if not math.isclose(calibration.intrinsics.matrix[0][0], camera.focal):
        raise ValueError(f"Unexpected focal metadata in {path}")
    corners = project(
        goal_points(calibration.goal_width_m, calibration.goal_height_m), camera
    )
    x, y = corners.T
    area = abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 2
    scores.update(
        opening_area_pct=100 * area / (WIDTH * HEIGHT),
        goal_status=calibration.goal_status,
        name=path.name,
        height_m=camera.position[1],
        angle_deg=round(
            math.degrees(math.atan2(camera.position[0], -camera.position[2])), 6
        ),
        focal_px=camera.focal,
        position_m=camera.position,
        goal_reason=calibration.solution.reason,
        joint_reason=joint.reason,
    )
    if joint.pose:
        scores["height_error_m"] = joint.pose.position_m[1] - camera.position[1]
        scores["focal_error_pct"] = 100 * (
            joint.intrinsics.matrix[0][0] / camera.focal - 1
        )
    for key, rows in (
        ("ideal", refit(report, refs, corners=corners)),
        ("centers", refit(report, refs, centers=True)),
        ("diameters", refit(report, refs, diameters=True)),
        ("mask", refit(report, refs, centers=True, diameters=True)),
        ("low_focal", refit(report, refs, scale=0.95)),
        ("high_focal", refit(report, refs, scale=1.05)),
    ):
        for row, replay in zip(scores["results"], rows, strict=True):
            if "error_m" in replay:
                row[key + "_error_m"] = replay["error_m"]
    return scores


def aggregate(cases):
    rows = [row for case in cases for row in case["results"]]
    errors = [r["error_m"] for r in rows if "error_m" in r]
    paired = [r for r in rows if "error_m" in r and "goal_only_error_m" in r]

    def shared(*keys):
        common = [r for r in rows if all(k in r for k in keys)]
        return {key: summarize([r[key] for r in common]) for key in keys}

    return {
        "sessions": len(cases),
        "complete": sum(c["joint"]["accepted"] == c["placements"] for c in cases),
        "placements": len(rows),
        "unmatched": sum(c["unmatched_observations"] for c in cases),
        "missing": dict(
            Counter(
                c.get("goal_reason")
                if c.get("joint_reason") == "missing_calibration"
                else r["reason"]
                for c in cases
                for r in c["results"]
                if "reason" in r
            )
        ),
        "joint": summarize(errors),
        "p95_abs_m": float(np.percentile(np.abs(errors), 95)) if errors else None,
        "max_abs_m": max(map(abs, errors), default=None),
        "diameter": summarize(
            [r["diameter_error_px"] for r in rows if "diameter_error_px" in r], "px"
        ),
        "height": summarize(
            [c["height_error_m"] for c in cases if "height_error_m" in c]
        ),
        "focal": summarize(
            [c["focal_error_pct"] for c in cases if "focal_error_pct" in c], "pct"
        ),
        "paired_goal_only": summarize([r["goal_only_error_m"] for r in paired]),
        "paired_joint": summarize([r["error_m"] for r in paired]),
        "ideal": summarize([r["ideal_error_m"] for r in rows if "ideal_error_m" in r]),
        "ball_paired": shared(
            "error_m", "centers_error_m", "diameters_error_m", "mask_error_m"
        ),
        "focal_paired": shared("low_focal_error_m", "error_m", "high_focal_error_m"),
    }


def analyze(output):
    cases = [camera_scores(output / name, cam) for name, cam in grid()]
    summary = {"overall": aggregate(cases)}
    for key, levels in (
        ("height_m", HEIGHTS),
        ("angle_deg", ANGLES),
        ("focal_px", FOCALS),
    ):
        summary[key] = {
            level: aggregate([c for c in cases if c[key] == level]) for level in levels
        }
    summary["control"] = camera_scores(output / "control", DEFAULT)
    summary["cases"] = cases
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["overall"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--texture", type=Path, default=Path("debug/football.jpg"))
    parser.add_argument("--model", type=Path, default=Path("debug/yolo11n-960.onnx"))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Reuse existing videos and fitted reports",
    )
    args = parser.parse_args()
    if args.rescore:
        return analyze(args.output)
    args.output.mkdir(parents=True)
    with ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=get_context("spawn")
    ) as pool:
        futures = [
            pool.submit(run, args, name, cam)
            for name, cam in [("control", DEFAULT), *grid()]
        ]
        for future in futures:
            future.result()
    analyze(args.output)


if __name__ == "__main__":
    main()
