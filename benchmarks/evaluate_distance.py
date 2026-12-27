"""Compare single-frame observations with nominal penalty marks, never fitting to the mark."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from strikevision.calibration.distance import estimate_distance
from strikevision.calibration.intrinsics import estimate_intrinsics
from strikevision.calibration.pose import estimate_pose
from strikevision.detection.ball import BallDetector
from strikevision.detection.goal import detect_goal
from strikevision.ingestion import read_photo
from strikevision.schemas import Opening


def solve(size, opening, equivalent):
    k = estimate_intrinsics(*size, focal_length_35mm_equivalent_mm=equivalent)
    return k, estimate_pose(opening, k)


def diagnostic(size, opening):
    # Offline check for possible crop or lens mismatch. Never pass the ball or
    # reference distance to this search. A shallow minimum can be misleading.
    candidates = []
    for equivalent in range(10, 601):
        k, solution = solve(size, opening, equivalent)
        if solution.pose:
            candidates.append(
                (solution.pose.reprojection_rmse_px, equivalent, k, solution)
            )
    return min(candidates) if candidates else None


def measure(center, k, solution, reference):
    shot = estimate_distance(center, k, solution)
    return {
        "pose_status": solution.status,
        "pose_reason": solution.reason,
        "rmse_px": solution.pose.reprojection_rmse_px if solution.pose else None,
        "shot": shot.model_dump(),
        "error_m": None if shot.distance_m is None else shot.distance_m - reference,
    }


def evaluate(row, photo_dir=None, detector=None):
    size = row["size"]
    opening = Opening.from_polygon(row["corners"])
    center = row["ball"]
    k, solution = solve(size, opening, row["equivalent_mm"])
    result = {
        "name": row["name"],
        "nominal_m": row["nominal_m"],
        "manual": measure(center, k, solution, row["nominal_m"]),
    }
    if solution.pose:
        # Isolate sensitivity to goal labeling. These are perturbations of the
        # same observation, not new test images or statistical confidence bounds.
        rng = np.random.default_rng(42)
        values = []
        for delta in rng.uniform(-1, 1, (200, 4, 2)):
            altered = Opening.from_polygon(np.asarray(row["corners"]) + delta)
            pose = estimate_pose(altered, k)
            shot = estimate_distance(center, k, pose)
            if shot.distance_m is not None:
                values.append(shot.distance_m)
        result["corner_jitter_1px"] = {
            "accepted_of_200": len(values),
            "p05_p95_m": np.percentile(values, [5, 95]).tolist() if values else None,
        }
    else:
        trial = diagnostic(size, opening)
        if trial:
            _, equivalent, fitted, alternative = trial
            result["goal_only_focal_experiment"] = {
                "equivalent_mm": equivalent,
                **measure(center, fitted, alternative, row["nominal_m"]),
            }

    if photo_dir is not None:
        path = photo_dir / row["photo"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected image content for {path}")
        image = read_photo(path)
        if "panel" in row:
            image = image.crop(row["panel"])
        if list(image.size) != size:
            raise ValueError(f"Unexpected image size for {path}")
        rgb = np.asarray(image)
        goal, _ = detect_goal(rgb)
        balls = detector.detect(rgb)
        observed = balls[0].center if len(balls) == 1 else None
        result["automatic"] = {
            "goal": goal.status,
            "goal_corners": goal.opening.polygon() if goal.opening else None,
            "ball_candidates": len(balls),
            "ball_px": observed,
            **measure(observed, k, estimate_pose(goal.opening, k), row["nominal_m"]),
        }
        if observed:
            result["manual_goal_detected_ball"] = measure(
                observed, k, solution, row["nominal_m"]
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, help="Also run detectors on originals")
    parser.add_argument("--model", type=Path, default=Path("debug/yolo11n.onnx"))
    args = parser.parse_args()
    rows = json.loads(Path(__file__).with_name("penalties.json").read_text())
    detector = BallDetector(args.model) if args.photos else None
    print(json.dumps([evaluate(row, args.photos, detector) for row in rows], indent=2))


if __name__ == "__main__":
    main()
