"""Replay independent, piecewise ballistic shots through reconstruction and scoring.

The camera and silhouette sampler are shared with project_flights, but shot motion
uses analytic piecewise parabolas. No fitter or estimated labels create truth.
"""

import argparse
import json
from itertools import product

import numpy as np
from project_flights import HEIGHT, WIDTH, _observation, camera

from strikevision.metrics import measure_flight
from strikevision.schemas import (
    ShotEvent,
    ShotMetrics,
    StationaryBall,
    TrackedFrame,
    TrackPoint,
)
from strikevision.trajectory import reconstruct

ORIGIN = (0, 0, -11)
RATE = (30, 60, 120)
# First interaction point, velocity after the interaction, expected decision.
# A front-side rebound without observed passage calls for abstention.
CASES = {
    "direct": ((1, 1, 0), None, "goal"),
    "size_outlier": ((-1, 1, 0), None, "goal"),
    "center_outlier": ((1, 1, 0), None, "goal"),
    "hidden_passage": ((1, 1, 0), None, "unknown"),
    "post_return": ((3.66, 1, -0.11), (-3, 0, -12), "unknown"),
    "bar_return": ((-1, 2.44, -0.11), (-1, -4, -11), "unknown"),
    "post_in": ((-3.57, 1, -0.064), (14, 1, 9), "goal"),
    "post_out": ((3.75, 1, -0.064), (14, 0, 9), "miss"),
    "net_return": ((1, 1, 1.8), (-2, 0, -10), "goal"),
    "side_net": ((-4.4, 1, 1.2), (5, 0, -9), "miss"),
    "pitch": ((0.5, 0.11, -3.4), (1, 1.5, 18), "goal"),
    "pitch_net": ((0.5, 0.11, -3.4), (1, 1.5, 18), "goal"),
}


def _ballistic(start, velocity, times):
    xyz = start + times[:, None] * velocity
    xyz[:, 1] -= 4.905 * times**2
    return xyz


def _case(name, fps, rng, noise):
    target, velocity, _ = CASES[name]
    impact = (target[2] - ORIGIN[2]) / rng.uniform(20, 23)
    duration = impact + (0.29 if name.startswith("pitch") else 0.23)
    phase = rng.uniform(0.1, 0.9)
    times = (np.arange(round(duration * fps)) + phase) / fps
    start = np.array([0, 0.11, -11])
    launch = (target - start) / impact
    launch[1] += 4.905 * impact
    xyz = _ballistic(start, launch, times)
    if velocity:
        after = times > impact
        xyz[after] = _ballistic(target, velocity, times[after] - impact)
        if name == "pitch_net":
            hit = impact + (1.2 - target[2]) / velocity[2]
            contact = _ballistic(target, velocity, np.array([hit - impact]))[0]
            xyz[times > hit] = _ballistic(
                contact, (-1, 0, -8), times[times > hit] - hit
            )
    initial = _observation(start, rng, noise)
    rows = []
    for i, (time, point) in enumerate(zip(times, xyz, strict=True), 1):
        if name == "hidden_passage" and abs(time - impact) < 0.1:
            continue
        candidate = _observation(point, rng, noise)
        if i == round(0.24 * fps):
            if name == "size_outlier":
                candidate.diameter_px *= 2
            if name == "center_outlier":
                candidate.center = (candidate.center[0] + 25, candidate.center[1] - 15)
        rows.append(
            TrackedFrame(
                frame_index=i + 15,
                timestamp_s=1 + time,
                width=WIDTH,
                height=HEIGHT,
                flags=[],
                track_id=1,
                crop_attempted=False,
                point=TrackPoint(
                    source="full", center=candidate.center, observation=candidate
                ),
            )
        )
    setup = StationaryBall(
        first_frame=0,
        last_frame=15,
        center=initial.center,
        diameter_px=initial.diameter_px,
    )
    shot = ShotEvent(
        shot_id=1,
        track_id=1,
        setup=setup,
        origin_px=setup.center,
        last_rest_frame=15,
        last_rest_s=1 + (phase - 1) / fps,
        contact_s=1 + (phase - 0.5) / fps,
        first_motion_frame=16,
        first_motion_s=rows[0].timestamp_s,
        confirmed_frame=19,
        observations=rows,
        last_observed_frame=rows[-1].frame_index,
        last_observed_s=rows[-1].timestamp_s,
        end_reason="end_of_stream",
        review_end_frame=rows[-1].frame_index,
    )
    return shot, launch, impact


def evaluate(seed, noise):
    rng = np.random.default_rng(seed)
    results = []
    for name, fps in product(CASES, RATE):
        shot, launch, impact = _case(name, fps, rng, noise)
        flight = reconstruct(shot, camera(), ORIGIN, origin_std_m=0.3)
        result = ShotMetrics(shot_id=1)
        measure_flight(
            result,
            flight,
            fps=fps,
            ball_diameter_m=0.22,
            goal_width_m=7.32,
            goal_height_m=2.44,
        )
        error = None
        if flight.samples:
            error = float(np.linalg.norm(flight.samples[0].velocity_mps - launch))
        results.append(
            {
                "case": name,
                "fps": fps,
                "expected": CASES[name][-1],
                "outcome": result.outcome,
                "frame_contact": result.frame_contact,
                "interaction": [
                    event.kind for event in getattr(flight, "interactions", [])
                ],
                "launch_error_mps": error,
                "pitch_error_ms": 1000 * (flight.bounce_s - 1 - impact)
                if flight.bounce_s
                else None,
                "reason": flight.reason or result.reasons.get("outcome"),
            }
        )
    decided = [r for r in results if r["outcome"] != "unknown"]
    errors = [
        r["launch_error_mps"] for r in results if r["launch_error_mps"] is not None
    ]
    return {
        "seed": seed,
        "noise_px": noise,
        "trials": len(results),
        "expected_decisions": sum(r["expected"] != "unknown" for r in results),
        "decisions": len(decided),
        "decision_errors": sum(r["outcome"] != r["expected"] for r in decided),
        "reconstructions": len(errors),
        "mean_launch_vector_error_mps": float(np.mean(errors)) if errors else None,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=941)
    parser.add_argument("--noise", type=float, default=0.2)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.seed, args.noise), indent=2, allow_nan=False))
