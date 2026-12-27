"""Measure shot segmentation against seeded synthetic contact times and non-kicks."""

import argparse
import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import product
from math import isfinite
from random import Random
from statistics import mean

from strikevision.foot import PoseFrame, PoseLandmark, is_retrieval
from strikevision.schemas import BallCandidate, TrackedFrame, TrackPoint
from strikevision.segmentation import segment_shots

_CONTACT = 0.537
_SECOND_CONTACT = 1.337
_TOLERANCE_S = 0.08


def _motion(t: float, start: float = _CONTACT, speed: float = 18.0) -> float:
    return speed * max(0.0, t - start)


@dataclass(frozen=True)
class Scenario:
    name: str
    contacts: tuple[float, ...]
    position: Callable[[float], tuple[float, float]]
    gap: tuple[float, float] = (0.0, 0.0)
    occlusion: tuple[float, float] = (0.0, 0.0)
    track_loss: tuple[float, float] = (0.0, 0.0)
    jitter_px: float = 0.2
    hand_carry: bool = False


SCENARIOS = (
    Scenario("straight_launch", (_CONTACT,), lambda t: (_motion(t), 0)),
    Scenario("noisy_launch", (_CONTACT,), lambda t: (_motion(t), 0), jitter_px=0.65),
    Scenario("stationary_jitter", (), lambda t: (0, 0), jitter_px=0.8),
    Scenario(
        "slow_retrieval",
        (),
        lambda t: (_motion(t, speed=-2.8), 0.4 * _motion(t, speed=2.8)),
    ),
    # A quick pickup can resemble a shot when only the ball track is available.
    Scenario(
        "fast_retrieval",
        (),
        lambda t: (_motion(t, speed=-13.0), _motion(t, speed=-10.0)),
        hand_carry=True,
    ),
    Scenario("interrupted_setup", (), lambda t: (_motion(t, start=0.105), 0)),
    Scenario(
        "gap_before_setup", (_CONTACT,), lambda t: (_motion(t), 0), gap=(0.13, 0.25)
    ),
    Scenario(
        "gap_at_contact", (_CONTACT,), lambda t: (_motion(t), 0), gap=(0.52, 0.58)
    ),
    Scenario(
        "short_occlusion",
        (_CONTACT,),
        lambda t: (_motion(t), 0),
        occlusion=(0.535, 0.575),
    ),
    Scenario(
        "direction_change",
        (_CONTACT,),
        lambda t: (_motion(min(t, 0.62)), _motion(t, start=0.62, speed=13.0)),
    ),
    Scenario(
        "repeated_launches",
        (_CONTACT, _SECOND_CONTACT),
        lambda t: (
            min(_motion(t), _motion(0.87))
            - _motion(t, start=_SECOND_CONTACT, speed=15),
            0,
        ),
    ),
    Scenario(
        "track_loss_after_launch",
        (_CONTACT,),
        lambda t: (_motion(t), 0),
        track_loss=(0.73, 0.99),
    ),
    Scenario(
        "gradual_acceleration",
        (_CONTACT,),
        lambda t: (32 * max(0.0, t - _CONTACT) ** 2, 0),
    ),
)


def generate(
    scenario: Scenario, fps: int, diameter_px: float, rng: Random
) -> Iterator[TrackedFrame]:
    """Project a piecewise motion profile in ball diameters plus measurement noise."""
    index = 0
    previous_tick = -1
    for tick in range(round(1.8 * fps)):
        time = tick / fps
        if scenario.gap[0] <= time < scenario.gap[1]:
            continue
        track_id = 1
        if scenario.track_loss[1] > 0 and time >= scenario.track_loss[1]:
            track_id = 2
        x, y = scenario.position(time)
        x = 720 + diameter_px * x + rng.gauss(0, scenario.jitter_px)
        y = 510 + diameter_px * y + rng.gauss(0, scenario.jitter_px)
        diameter = diameter_px * (1 + rng.gauss(0, 0.018))
        radius = diameter / 2
        if scenario.track_loss[0] <= time < scenario.track_loss[1]:
            point = TrackPoint(source="missing")
            track_id = None
        elif scenario.occlusion[0] <= time < scenario.occlusion[1]:
            point = TrackPoint(source="predicted", center=(x, y))
        else:
            ball = BallCandidate(
                box_xyxy=(x - radius, y - radius, x + radius, y + radius),
                confidence=0.9,
                center=(x, y),
                diameter_px=diameter,
                measurement="circle",
            )
            point = TrackPoint(source="full", center=ball.center, observation=ball)
        yield TrackedFrame(
            frame_index=index,
            timestamp_s=time,
            width=1920,
            height=1080,
            flags=["possible_gap"] if tick > previous_tick + 1 else [],
            track_id=track_id,
            point=point,
            crop_attempted=False,
        )
        previous_tick = tick
        index += 1


def _poses(scenario: Scenario, rows, diameter: float, rng: Random) -> list[PoseFrame]:
    if not scenario.hand_carry:
        return []
    poses = []
    for row in rows:
        x, y = scenario.position(row.timestamp_s)
        poses.append(
            PoseFrame(
                frame_index=row.frame_index,
                timestamp_s=row.timestamp_s,
                width=row.width,
                height=row.height,
                left_wrist=PoseLandmark(
                    x=720 + diameter * (x + 0.2) + rng.gauss(0, 0.2),
                    y=510 + diameter * (y - 0.3) + rng.gauss(0, 0.2),
                    visibility=0.95,
                ),
            )
        )
    return poses


def match_contacts(
    truth: tuple[float, ...],
    predictions: list[float],
    tolerance_s: float = _TOLERANCE_S,
) -> tuple[float, ...]:
    """Maximize one-to-one time-local matches, then minimize absolute timing error."""
    return tuple(
        predictions[j] - truth[i]
        for i, j in match_contact_indices(truth, predictions, tolerance_s)
    )


def match_contact_indices(
    truth: Sequence[float],
    predictions: Sequence[float],
    tolerance_s: float = _TOLERANCE_S,
) -> list[tuple[int, int]]:
    """Return chronological pairs of original indices, preserving one-to-one matches."""
    if not isfinite(tolerance_s) or tolerance_s <= 0:
        raise ValueError("Contact tolerance must be positive and finite")
    if not all(map(isfinite, truth)) or not all(map(isfinite, predictions)):
        raise ValueError("Contact times must be finite")
    ordered_truth = sorted(range(len(truth)), key=truth.__getitem__)
    ordered_predictions = sorted(range(len(predictions)), key=predictions.__getitem__)
    earlier = [(0, 0.0)] * (len(predictions) + 1)
    decisions = []
    for i in ordered_truth:
        current = [(0, 0.0)]
        decision = bytearray(len(predictions))
        for column, j in enumerate(ordered_predictions):
            skip_prediction, skip_truth = current[-1], earlier[column + 1]
            best = max(skip_prediction, skip_truth)
            decision[column] = 0 if skip_prediction >= skip_truth else 1
            error = abs(predictions[j] - truth[i])
            count, negative_error = earlier[column]
            paired = (count + 1, negative_error - error)
            if error <= tolerance_s + 1e-9 and paired > best:
                decision[column] = 2
                best = paired
            current.append(best)
        decisions.append(decision)
        earlier = current
    row, column = len(truth) - 1, len(predictions) - 1
    pairs = []
    while row >= 0 and column >= 0:
        action = decisions[row][column]
        if action == 2:
            pairs.append((ordered_truth[row], ordered_predictions[column]))
        if action != 0:
            row -= 1
        if action != 1:
            column -= 1
    pairs.reverse()
    return pairs


def _metrics(truth: int, predicted: int, errors_s: Sequence[float]) -> dict:
    matched = len(errors_s)
    return {
        "contacts": truth,
        "predictions": predicted,
        "true_positives": matched,
        "false_positives": predicted - matched,
        "false_negatives": truth - matched,
        "precision": matched / predicted if predicted else None,
        "recall": matched / truth if truth else None,
        "timing_bias_ms": 1000 * mean(errors_s) if errors_s else None,
        "timing_mae_ms": 1000 * mean(map(abs, errors_s)) if errors_s else None,
        "timing_max_abs_ms": 1000 * max(map(abs, errors_s)) if errors_s else None,
    }


def evaluate(seed: int = 701, tolerance_s: float = _TOLERANCE_S) -> dict:
    cases = {}
    all_errors = []
    assisted_errors = []
    total_contacts = total_predictions = 0
    all_brackets = []
    assisted_predictions = 0
    for scenario in SCENARIOS:
        trials = []
        case_errors = []
        case_assisted_errors = []
        case_brackets = []
        for fps, diameter in product((30, 60, 120), (8, 20, 36)):
            key = f"{seed}/{scenario.name}/{fps}/{diameter}"
            rows = list(generate(scenario, fps, diameter, Random(key)))
            report = segment_shots(rows)
            predictions = [shot.contact_s for shot in report.shots]
            matches = match_contact_indices(scenario.contacts, predictions, tolerance_s)
            errors = [predictions[j] - scenario.contacts[i] for i, j in matches]
            brackets = [
                report.shots[j].last_rest_s
                <= scenario.contacts[i]
                <= report.shots[j].first_motion_s
                for i, j in matches
            ]
            poses = _poses(scenario, rows, diameter, Random(f"{key}/pose"))
            assisted = [
                shot.contact_s
                for shot in report.shots
                if not poses or not is_retrieval(shot, poses)
            ]
            pose_errors = match_contacts(scenario.contacts, assisted, tolerance_s)
            case_errors.extend(errors)
            case_assisted_errors.extend(pose_errors)
            case_brackets.extend(brackets)
            trials.append(
                {
                    "fps": fps,
                    "diameter_px": diameter,
                    "truth_s": scenario.contacts,
                    "predicted_s": predictions,
                    "pose_assisted_s": assisted,
                    "bracket_coverage": mean(brackets) if brackets else None,
                    **_metrics(len(scenario.contacts), len(predictions), errors),
                }
            )
        contacts = sum(trial["contacts"] for trial in trials)
        predicted = sum(trial["predictions"] for trial in trials)
        cases[scenario.name] = {
            **_metrics(contacts, predicted, case_errors),
            "pose_assisted": _metrics(
                contacts,
                sum(len(row["pose_assisted_s"]) for row in trials),
                case_assisted_errors,
            ),
            "bracket_coverage": mean(case_brackets) if case_brackets else None,
            "trials": trials,
        }
        all_errors.extend(case_errors)
        assisted_errors.extend(case_assisted_errors)
        all_brackets.extend(case_brackets)
        assisted_predictions += cases[scenario.name]["pose_assisted"]["predictions"]
        total_contacts += contacts
        total_predictions += predicted
    return {
        "seed": seed,
        "tolerance_s": tolerance_s,
        "overall": _metrics(total_contacts, total_predictions, all_errors),
        "pose_assisted": _metrics(
            total_contacts, assisted_predictions, assisted_errors
        ),
        "bracket_coverage": mean(all_brackets) if all_brackets else None,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=701)
    parser.add_argument("--tolerance-s", type=float, default=_TOLERANCE_S)
    args = parser.parse_args()
    try:
        report = evaluate(args.seed, args.tolerance_s)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
