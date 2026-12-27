import json
from math import hypot
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from strikevision.calibration.distance import estimate_distance
from strikevision.cli import app
from strikevision.schemas import (
    BallCandidate,
    BallFrame,
    CalibrationReport,
    CameraPose,
    EstimatedIntrinsics,
    Opening,
    PoseEstimate,
)
from strikevision.workflows import distance

K = EstimatedIntrinsics(
    width=1920, height=1080, matrix=((1000, 0, 960), (0, 1000, 540), (0, 0, 1))
)
LEVEL = PoseEstimate(
    status="estimated",
    pose=CameraPose(
        position_m=(0, 1.61, -21),
        rotation_cv=np.eye(3),
        translation_cv_m=(0, 1.61, 21),
        forward=(0, 0, 1),
        reprojection_rmse_px=0,
    ),
)


@pytest.mark.parametrize("x,z", [(0, -11), (3, -4), (-4, -12), (0, -17)])
def test_ground_range(x, z):
    depth = 21 + z
    center = (960 + 1000 * x / depth, 540 + 1500 / depth)
    result = estimate_distance(center, K, LEVEL)
    assert result.status == "estimated"
    assert result.origin_m == pytest.approx((x, 0, z))
    assert result.distance_m == pytest.approx(hypot(x, z))


def test_radius_and_sensitivity():
    result = estimate_distance((960, 690), K, LEVEL)
    assert result.pixel_sensitivity_m == pytest.approx(10 / 150)
    smaller = estimate_distance((960, 690), K, LEVEL, ball_diameter_m=0.16)
    assert smaller.distance_m == pytest.approx(10.8)
    with pytest.raises(ValueError, match="diameter"):
        estimate_distance((960, 690), K, LEVEL, ball_diameter_m=-0.01)


@pytest.mark.parametrize(
    "center,reason",
    [
        ((960, 540.5), "near_horizon"),
        ((960, 300), "behind_camera"),
        ((960, 580), "outside_field"),
        ((-1, 690), "invalid_center"),
        ((float("nan"), 690), "invalid_center"),
        (None, "no_stationary_ball"),
    ],
)
def test_reject_bad_intersection(center, reason):
    result = estimate_distance(center, K, LEVEL)
    assert result.reason == reason
    assert result.distance_m is None and result.origin_m is None


def test_requires_calibration():
    center = (960, 690)
    assert estimate_distance(center, None, LEVEL).reason == "missing_intrinsics"
    for status, reason in [
        ("unavailable", "missing_pose"),
        ("ambiguous", "ambiguous_pose"),
    ]:
        assert (
            estimate_distance(center, K, PoseEstimate(status=status)).reason == reason
        )


def frame(i, x=960):
    ball = BallCandidate(
        box_xyxy=(x - 11, 679, x + 11, 701),
        center=(x, 690),
        confidence=0.9,
        measurement="circle",
        diameter_px=22,
    )
    return BallFrame(
        frame_index=i,
        timestamp_s=i / 30,
        flags=[],
        width=1920,
        height=1080,
        candidates=[ball],
    )


def test_stationary_window():
    moving = [frame(i, 900 + i) for i in range(20)]
    assert distance.stationary_ball(moving) is None
    jitter = [frame(i, 960 + i % 3 - 1) for i in range(20, 27)]
    stable = distance.stationary_ball(moving + jitter)
    assert stable.center == (960, 690)
    assert stable.first_frame == 20
    assert stable.last_frame >= 25
    with pytest.raises(ValueError, match="dimensions"):
        distance.stationary_ball(jitter, image_size=(1080, 1920))


def test_stationarity_tracks_elapsed_time_and_size():
    frames = [frame(i) for i in range(20)]
    for i, sample in enumerate(frames):
        sample.timestamp_s = i / 120
    assert distance.stationary_ball(frames[:18]) is None
    assert distance.stationary_ball(frames).last_frame == 18
    frames[9].candidates[0].box_xyxy = (940, 670, 980, 710)
    assert distance.stationary_ball(frames) is None


@pytest.mark.parametrize("issue", ["gap", "empty", "multiple", "clipped", "timestamp"])
def test_stationarity_requires_uninterrupted_detections(issue):
    frames = [frame(i) for i in range(10)]
    bad = frames[4]
    if issue == "gap":
        bad.flags.append("possible_gap")
    if issue == "empty":
        bad.candidates.clear()
    if issue == "multiple":
        bad.candidates *= 2
    if issue == "clipped":
        bad.candidates[0].measurement = "clipped"
    if issue == "timestamp":
        bad.timestamp_s = None
    assert distance.stationary_ball(frames) is None


def test_distance_cli(monkeypatch, tmp_path):
    calibration = CalibrationReport(
        goal_width_m=7.32,
        goal_height_m=2.44,
        goal_status="candidate",
        opening=Opening.from_polygon(
            [(786, 500), (1134, 500), (1134, 617), (786, 617)]
        ),
        intrinsics=K,
        solution=LEVEL,
    )
    monkeypatch.setattr(distance, "calibrate_video", lambda *a, **kw: calibration)
    monkeypatch.setattr(
        distance, "video_balls", lambda *a, **kw: (frame(i) for i in range(10))
    )
    result = CliRunner().invoke(
        app, ["distance", "example.mov", "--debug", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report == json.loads((tmp_path / "distance.json").read_text())
    assert report["shot"]["distance_m"] == pytest.approx(11)
    assert report["stationary_ball"]["first_frame"] == 0
    calibration.solution = PoseEstimate(status="ambiguous")
    assert (
        distance.shooting_distance(Path("x"), Path("y")).shot.reason == "ambiguous_pose"
    )


def test_ground_intersection_cannot_straddle_goal_plane():
    shot = estimate_distance((960, 612), K, LEVEL)
    assert shot.status == "unavailable" and shot.reason == "high_uncertainty"
    assert shot.pixel_sensitivity_m > 0.25
    assert shot.origin_m is None and shot.distance_m is None


def test_repeated_placement_pools_center_and_size_without_order_bias():
    from strikevision.schemas import StationaryBall
    from strikevision.workflows.distance import group_placements

    balls = [
        StationaryBall(
            first_frame=i,
            last_frame=i + 8,
            center=(420 + offset, 293 - offset),
            diameter_px=18 + offset,
            circle_count=9,
        )
        for i, offset in [(0, 0.3), (40, -0.3), (80, 0.1), (120, -0.1)]
    ]
    for order in (balls, balls[::-1]):
        placements, mapping = group_placements(order)
        assert mapping == [0] * 4
        (ball,) = placements
        assert ball.center == pytest.approx((420, 293))
        assert ball.diameter_px == pytest.approx(18)
        assert ball.source_windows == [(0, 8), (40, 48), (80, 88), (120, 128)]
        assert ball.circle_count == 36
