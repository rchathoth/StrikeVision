"""Evaluate track identity and provenance against seeded detector proposals."""

import argparse
import json
from itertools import product
from math import dist
from random import Random
from statistics import mean

from strikevision.schemas import BallCandidate
from strikevision.tracking.ball import BallTracker

_WIDTH, _HEIGHT = 1280, 720

SCENARIOS = (
    "gap",
    "obscured_launch",
    "gradual_gap",
    "strong_acceleration_gap",
    "ambiguous",
    "rebound",
    "curved_gap",
    "blur",
)


def _candidate(x, y, diameter, confidence=0.81):
    radius = diameter / 2
    return BallCandidate(
        center=(x, y),
        box_xyxy=(x - radius, y - radius, x + radius, y + radius),
        confidence=confidence,
        diameter_px=diameter,
        measurement="circle",
    )


def _proposals(scenario, fps, diameter, rng):
    for frame in range(round(0.92 * fps)):
        time = frame / fps
        elapsed = max(0.0, time - 0.38)
        x, y = 520 + 18 * diameter * elapsed, 340.0
        occluded = False
        if scenario == "gradual_gap":
            x = 520 + diameter * 72 * elapsed**2
            occluded = 0.42 <= time < 0.51
        elif scenario == "strong_acceleration_gap":
            x = 520 + diameter * 144 * elapsed**2
            occluded = 0.43 <= time < 0.52
        elif scenario == "obscured_launch":
            occluded = 0.38 <= time < 0.45
        elif scenario == "rebound":
            x -= diameter * 34 * max(0.0, time - 0.65)
            occluded = 0.66 <= time < 0.71
        elif scenario == "ambiguous":
            occluded = 0.50 <= time < 0.56
        elif scenario == "gap":
            occluded = 0.50 <= time < 0.59
        elif scenario == "curved_gap":
            y += diameter * 17 * elapsed**2
            occluded = 0.50 <= time < 0.59
        radius = diameter / 2
        if not (radius <= x < _WIDTH - radius and radius <= y < _HEIGHT - radius):
            break
        ball = _candidate(
            x + rng.gauss(0, 0.18),
            y + rng.gauss(0, 0.18),
            diameter * (1 + rng.gauss(0, 0.015)),
        )
        if scenario == "blur" and 0.44 < time < 0.52:
            ball = ball.model_copy(
                update={
                    "measurement": "elongated",
                    "diameter_px": None,
                    "box_xyxy": (
                        x - 1.65 * diameter,
                        y - diameter / 2,
                        x + 1.65 * diameter,
                        y + diameter / 2,
                    ),
                }
            )
        candidates = [] if occluded else [ball]
        if scenario == "ambiguous" and 0.44 < time < 0.64:
            candidates.append(
                _candidate(x + 0.27 * diameter, y + 0.35 * diameter, diameter, 0.94)
            )
        if scenario == "gap" and 0.53 < time < 0.56:
            candidates.append(
                _candidate(x + 0.8 * diameter, y + 0.6 * diameter, diameter, 0.94)
            )
        yield time, (x, y), None if occluded else ball, candidates


def _metrics(visible, detected, retained, false, measured_errors, predicted_errors):
    return {
        "visible_frames": visible,
        "correct_associations": detected,
        "same_id_associations": retained,
        "false_associations": false,
        "missed_associations": visible - detected,
        "detection_coverage": detected / visible if visible else None,
        "identity_coverage": retained / visible if visible else None,
        "measured_mae_px": mean(measured_errors) if measured_errors else None,
        "prediction_samples": len(predicted_errors),
        "prediction_mae_diameters": (
            mean(predicted_errors) if predicted_errors else None
        ),
    }


def evaluate(seed=701):
    cases = {}
    for scenario in SCENARIOS:
        visible = detected = retained = false = 0
        measured_errors, predicted_errors, trials = [], [], []
        for fps, diameter in product((30, 60, 120), (8, 20, 36)):
            rng = Random(f"{seed}/{scenario}/{fps}/{diameter}")
            tracker = BallTracker(_WIDTH, _HEIGHT)
            trial_visible = trial_detected = trial_retained = trial_false = 0
            trial_measured, trial_predicted = [], []
            for time, center, ball, candidates in _proposals(
                scenario, fps, diameter, rng
            ):
                point = tracker.step(time, candidates)
                trial_visible += ball is not None
                if point.observation is not None:
                    if point.observation is ball:
                        trial_detected += 1
                        trial_retained += tracker.track_id == 1
                        trial_measured.append(dist(center, point.center))
                    else:
                        trial_false += 1
                elif point.center is not None:
                    trial_predicted.append(dist(center, point.center) / diameter)
            trials.append(
                {
                    "fps": fps,
                    "diameter_px": diameter,
                    **_metrics(
                        trial_visible,
                        trial_detected,
                        trial_retained,
                        trial_false,
                        trial_measured,
                        trial_predicted,
                    ),
                }
            )
            visible += trial_visible
            detected += trial_detected
            retained += trial_retained
            false += trial_false
            measured_errors.extend(trial_measured)
            predicted_errors.extend(trial_predicted)
        cases[scenario] = {
            **_metrics(
                visible, detected, retained, false, measured_errors, predicted_errors
            ),
            "trials": trials,
        }
    return {"seed": seed, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=701)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.seed), indent=2))


if __name__ == "__main__":
    main()
