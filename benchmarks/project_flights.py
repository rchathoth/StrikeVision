"""Generate labeled synthetic tracks, poses and camera inputs for session replay."""

import argparse
import json
from pathlib import Path

import numpy as np
from render_session import DEFAULT, FOCAL, HEIGHT, PRINCIPAL, WIDTH, project
from scipy.integrate import odeint

from strikevision.calibration.pose import goal_points
from strikevision.foot import PoseFrame, PoseLandmark
from strikevision.schemas import (
    BallCandidate,
    CalibrationReport,
    CameraPose,
    EstimatedIntrinsics,
    Opening,
    PoseEstimate,
    TrackedFrame,
    TrackPoint,
)

# Initial X, upward speed, lateral speed, turn rate, observed seconds, true outcome.
# Last two examples test loss before crossing and unresolved post clearance.
SCENES = (
    (0, 5, 2, 0, 0.68, "goal"),
    (1, 4, 8, 0, 0.68, "miss"),
    (-1, 5, -2, 0.36, 0.68, "goal"),
    (0, 9, 1, 0, 0.68, "miss"),
    (0, 4, 1, 0, 0.23, "unknown"),
    (0, 5, 7.3, 0, 0.68, "unknown"),
)


def camera():
    axes = DEFAULT.axes
    return CalibrationReport(
        goal_width_m=7.32,
        goal_height_m=2.44,
        goal_status="candidate",
        opening=Opening.from_polygon(project(goal_points(7.32, 2.44))),
        intrinsics=EstimatedIntrinsics(
            method="35mm_equivalent_diagonal",
            width=WIDTH,
            height=HEIGHT,
            matrix=[[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1]],
        ),
        solution=PoseEstimate(
            status="estimated",
            pose=CameraPose(
                position_m=DEFAULT.position,
                forward=axes[2],
                rotation_cv=axes * [1, -1, 1],
                translation_cv_m=-axes @ DEFAULT.position,
                reprojection_rmse_px=0,
            ),
        ),
    )


def _path(times, x, vy, vx, turn):
    def derivative(state, _):
        velocity = state[3:]
        force = (
            turn * np.cross([0, 1, 0], velocity)
            - 0.01 * np.linalg.norm(velocity) * velocity
        )
        force[1] -= 9.81
        return [*velocity, *force]

    return odeint(derivative, [x, 0.11, -11, vx, vy, 22], times)


def _observation(xyz, rng, noise):
    # Use an independently sampled perspective silhouette.
    c = DEFAULT.axes @ (xyz - DEFAULT.position)
    d = np.linalg.norm(c)
    unit = c / d
    right = np.cross(unit, [0, 1, 0])
    right /= np.linalg.norm(right)
    angles = np.arange(128)[:, None] * np.pi / 64
    rim = np.cos(angles) * right + np.sin(angles) * np.cross(unit, right)
    ratio = 1 - (0.11 / d) ** 2
    circle = ratio * c + 0.11 * np.sqrt(ratio) * rim
    pixels = PRINCIPAL + FOCAL * circle[:, :2] / circle[:, 2:]
    x, y = (pixels.max(axis=0) + pixels.min(axis=0)) / 2 + rng.normal(0, noise, 2)
    u, v = pixels.T
    area = abs(u @ np.roll(v, 1) - v @ np.roll(u, 1)) / 2
    r = np.sqrt(area / np.pi) + rng.normal(0, noise / 2)
    return BallCandidate(
        center=(x, y),
        box_xyxy=(x - r, y - r, x + r, y + r),
        measurement="ellipse",
        diameter_px=2 * r,
        confidence=0.9,
    )


def _pose(index, timestamp, relative, origin, left):
    def landmark(dx, dy):
        return PoseLandmark(x=origin[0] + dx, y=origin[1] + dy, visibility=0.95)

    swing = min(0, relative) * 520
    moving = (landmark(swing - 15, -7), landmark(swing, 0))
    still = (landmark(30, -5), landmark(35, 0))
    (la, lt), (ra, rt) = (moving, still) if left else (still, moving)
    return PoseFrame(
        frame_index=index,
        timestamp_s=timestamp,
        width=WIDTH,
        height=HEIGHT,
        left_ankle=la,
        left_toe=lt,
        right_ankle=ra,
        right_toe=rt,
    )


def generate(directory: Path, *, fps=60, seed=115, noise=0.12):
    if not np.isfinite(noise) or noise < 0 or fps <= 0:
        raise ValueError("Expected positive FPS and nonnegative pixel noise")
    directory.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    (directory / "calibration.json").write_text(
        camera().model_dump_json(indent=2) + "\n"
    )
    truth = []
    with (
        (directory / "track.jsonl").open("w") as track,
        (directory / "poses.jsonl").open("w") as poses,
    ):
        index = 0
        for n, (x, vy, vx, turn, duration, outcome) in enumerate(SCENES, 1):
            rest = round(0.45 * fps)
            contact = (index + rest - 0.7) / fps
            times = (np.arange(round(duration * fps)) + 0.7) / fps
            states = _path(np.r_[0, times], x, vy, vx, turn)
            origin = project(states[0, :3])
            for i in range(rest + len(times) + round(0.35 * fps)):
                t = index / fps
                point = TrackPoint(source="missing")
                if i < rest + len(times):
                    ball = _observation(states[max(0, i - rest + 1), :3], rng, noise)
                    point = TrackPoint(
                        source="full", center=ball.center, observation=ball
                    )
                    if -0.17 <= t - contact <= 0.06:
                        poses.write(
                            _pose(
                                index, t, t - contact, origin, n % 2
                            ).model_dump_json()
                            + "\n"
                        )
                row = TrackedFrame(
                    frame_index=index,
                    timestamp_s=t,
                    width=WIDTH,
                    height=HEIGHT,
                    track_id=n if point.observation else None,
                    point=point,
                    flags=[],
                    crop_attempted=False,
                )
                track.write(row.model_dump_json() + "\n")
                index += 1
            dense = np.linspace(0, duration, 1001)
            xyz = _path(dense, x, vy, vx, turn)[:, :3]
            crossing = np.interp(0, xyz[:, 2], dense) if xyz[-1, 2] > 0 else None
            elapsed = crossing if crossing is not None else times[-1]
            reference = _path(np.linspace(0, elapsed, 1001), x, vy, vx, turn)[:, :3]
            offsets = reference - reference[0]
            dx, dz = offsets[-1, [0, 2]]
            curve = np.max(abs(offsets[:, 0] * dz - offsets[:, 2] * dx)) / np.hypot(
                dx, dz
            )
            length = np.linalg.norm(np.diff(reference, axis=0), axis=1).sum()
            truth.append(
                {
                    "shot_id": n,
                    "contact_s": contact,
                    "foot": "left" if n % 2 else "right",
                    "outcome": outcome,
                    "distance_m": np.hypot(x, 11),
                    "flight_time_s": crossing,
                    "average_speed_mps": length / elapsed,
                    "curvature_m": curve,
                    "peak_speed_mps": np.linalg.norm(states[0, 3:]),
                    "placement_m": [
                        np.interp(0, xyz[:, 2], col) for col in xyz[:, :2].T
                    ]
                    if crossing
                    else None,
                }
            )
    (directory / "truth.json").write_text(json.dumps(truth, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=int, choices=[30, 60, 120], default=60)
    parser.add_argument("--seed", type=int, default=115)
    parser.add_argument(
        "--noise", type=float, default=0.12, help="Pixel standard deviation"
    )
    args = parser.parse_args()
    generate(args.output, fps=args.fps, seed=args.seed, noise=args.noise)
