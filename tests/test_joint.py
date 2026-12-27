import json
from pathlib import Path

import numpy as np
import pytest
from test_distance import frame
from test_pose import project
from typer.testing import CliRunner

from strikevision.calibration.distance import estimate_distance
from strikevision.calibration.joint import joint_calibration
from strikevision.calibration.pose import estimate_pose
from strikevision.cli import app
from strikevision.schemas import (
    CalibrationReport,
    EstimatedIntrinsics,
    Opening,
    StationaryBall,
)
from strikevision.workflows import distance

POSITIONS = [(0, -11), (5, -12), (0, -15), (8, -15)]


def setup_scene(position=(6, 2, -23), scale=1, k1=0, diameter=0.22, roll=0):
    corners, axes = project(position, roll=roll)
    k = EstimatedIntrinsics(
        width=1920,
        height=1080,
        matrix=((1000 / scale, 0, 960), (0, 1000 / scale, 540), (0, 0, 1)),
    )

    def distort(points):
        xy = (points - [960, 540]) / 1000
        return points + 1000 * k1 * xy * (xy**2).sum(axis=1, keepdims=True)

    opening = Opening.from_polygon(distort(corners))
    report = CalibrationReport(
        goal_status="candidate",
        opening=opening,
        goal_height_m=2.44,
        goal_width_m=7.32,
        intrinsics=k,
        solution=estimate_pose(opening, k),
    )
    balls = []
    for i, (x, z) in enumerate(POSITIONS):
        # Independently project the circle of tangent points on a sphere.
        radius = diameter / 2
        center = axes @ ([x, radius, z] - np.array(position))
        depth = np.linalg.norm(center)
        axis = center / depth
        right = np.cross(axis, [0, 1, 0])
        right /= np.linalg.norm(right)
        angles = np.arange(1024)[:, None] * 2 * np.pi / 1024
        circle = np.cos(angles) * right + np.sin(angles) * np.cross(axis, right)
        fraction = 1 - (radius / depth) ** 2
        rim = fraction * center + radius * np.sqrt(fraction) * circle
        pixels = distort(1000 * rim[:, :2] / rim[:, 2:] + [960, 540])
        u, v = pixels.T
        area = abs(u @ np.roll(v, 1) - v @ np.roll(u, 1)) / 2
        balls.append(
            StationaryBall(
                first_frame=i * 10,
                last_frame=i * 10 + 5,
                center=(pixels.min(axis=0) + pixels.max(axis=0)) / 2,
                diameter_px=2 * np.sqrt(area / np.pi),
            )
        )
    return report, balls


def test_recover_joint_pose_and_custom_spheres():
    report, balls = setup_scene(diameter=0.19, roll=0.12)
    result = joint_calibration(report, balls, ball_diameter_m=0.19)
    assert result.status == "estimated"
    assert 0 < result.confidence <= 1
    assert 0 < result.focal_scale_std <= 0.06
    assert result.pose.position_m == pytest.approx((6, 2, -23), abs=0.001)
    assert result.intrinsics.matrix[0][0] == pytest.approx(1000, abs=0.01)
    assert result.radial_k1 == pytest.approx(0, abs=0.0001)
    for shot, (x, z) in zip(result.shots, POSITIONS, strict=True):
        assert shot.distance_m == pytest.approx(np.hypot(x, z), abs=0.001)
        assert shot.origin_m == pytest.approx((x, 0, z), abs=0.001)
        assert shot.distance_std_m > 0
    json.loads(result.model_dump_json())


def test_original_low_reprojection_error_case():
    # Stored native corners from the original 11 m synthetic clip (three frames).
    opening = Opening.from_polygon(
        [
            (482.52267, 343.77533),
            (810.20306, 343.77823),
            (809.54297, 461.39597),
            (483.85056, 452.88257),
        ]
    )
    k = EstimatedIntrinsics(
        width=1280, height=800, matrix=((1100, 0, 640), (0, 1100, 400), (0, 0, 1))
    )
    report = CalibrationReport(
        goal_status="candidate",
        opening=opening,
        intrinsics=k,
        goal_width_m=7.32,
        goal_height_m=2.44,
        solution=estimate_pose(opening, k),
    )
    ball = StationaryBall(
        first_frame=0, last_frame=5, center=(408.27733, 521.71723), diameter_px=18.35995
    )
    baseline = estimate_distance(ball.center, k, report.solution)
    assert report.solution.pose.reprojection_rmse_px < 0.30
    assert baseline.distance_m == pytest.approx(9.49, abs=0.01)
    result = joint_calibration(report, [ball])
    assert abs(result.shots[0].distance_m - 11) < 0.30
    assert result.shots[0].distance_std_m > 0.4
    assert abs(result.pose.position_m[1] - 2) < 0.15


def test_shared_lens_and_incomplete_measurements():
    report, balls = setup_scene(scale=1.06, k1=-0.06)
    single = joint_calibration(report, balls[:1])
    balls[1].diameter_px = None
    result = joint_calibration(report, balls)
    assert result.status == "estimated"
    assert result.diameter_residuals_px[1] is None
    assert result.shots[1].distance_m == pytest.approx(13, abs=1)
    assert result.intrinsics.matrix[0][0] > report.intrinsics.matrix[0][0]
    assert result.radial_k1 < 0
    assert result.shots[0].distance_std_m < single.shots[0].distance_std_m


def test_reject_missing_and_inconsistent_evidence():
    report, balls = setup_scene()
    assert joint_calibration(report, []).reason == "no_stationary_ball"
    with pytest.raises(ValueError, match="diameter"):
        joint_calibration(report, balls, ball_diameter_m=0)
    balls[0].diameter_px = None
    assert joint_calibration(report, balls[:1]).reason == "no_reliable_diameter"
    balls[1].diameter_px = 100
    assert joint_calibration(report, balls).reason == "inconsistent_geometry"
    balls[1].center = (-1, 10)
    assert joint_calibration(report, balls).reason == "invalid_observation"
    report.opening = None
    assert joint_calibration(report, balls).reason == "missing_calibration"


def test_near_frontal_camera():
    report, balls = setup_scene(position=(0, 1.6, -35))
    assert report.solution.status == "ambiguous"
    result = joint_calibration(report, balls)
    assert result.status == "estimated"
    assert result.pose.position_m == pytest.approx((0, 1.6, -35), abs=0.001)


def test_distinct_windows_and_unstable_diameter():
    frames = [frame(i, 960 if i < 20 or i >= 40 else 1060) for i in range(60)]
    for i, f in enumerate(frames[20:40]):
        f.candidates[0].diameter_px = 24 if i % 2 else 18
    first, second = distance.stationary_placements(frames)
    assert first.diameter_px == 22 and first.circle_count >= 5
    assert second.diameter_px is None
    assert second.center == (1060, 690)


def test_joint_cli(monkeypatch, tmp_path):
    report, balls = setup_scene()

    def frames(*a, **kw):
        for i, b in enumerate(balls):
            for j in range(9):
                sample = frame(i * 9 + j, b.center[0])
                sample.candidates[0].center = b.center
                sample.candidates[0].diameter_px = b.diameter_px
                yield sample

    monkeypatch.setattr(distance, "calibrate_video", lambda *a, **kw: report)
    monkeypatch.setattr(distance, "video_balls", frames)
    result = CliRunner().invoke(
        app, ["distance", "session.mov", "--joint", "--debug", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data == json.loads((tmp_path / "distance.json").read_text())
    assert data["shot"] == data["joint"]["shots"][0]
    assert len(data["joint"]["observations"]) == 4
    for ball in balls:
        ball.diameter_px = None
    fallback = distance.shooting_distance(Path("a"), Path("b"), joint=True)
    assert fallback.joint.reason == "no_reliable_diameter"
    assert fallback.shot.status == "estimated"


def test_reject_sustained_slow_roll():
    rolling = [frame(i, 960 + 0.25 * i) for i in range(100)]
    assert distance.stationary_ball(rolling) is not None
    assert distance.stationary_placements(rolling) == []


def test_corner_jitter_and_low_information():
    report, balls = setup_scene()
    steady = joint_calibration(report, balls)
    report.corner_jitter_px = 2
    noisy = joint_calibration(report, balls)
    assert noisy.confidence < steady.confidence
    assert noisy.shots[0].distance_std_m > steady.shots[0].distance_std_m
    report, balls = setup_scene(position=(0, 1.6, -85))
    distant = joint_calibration(report, balls)
    assert distant.shots and distant.confidence < noisy.confidence
    assert all(
        s.reason == "high_uncertainty" and s.distance_m is None for s in distant.shots
    )


def test_window_accepts_equal_area_ellipse_diameters():
    frames = [frame(i) for i in range(6)]
    for i, sample in enumerate(frames):
        sample.candidates[0].measurement = "ellipse" if i < 5 else "circle"
        sample.candidates[0].diameter_px = 22 + 0.25 * (i % 2)
    placement = distance.stationary_ball(frames)
    assert placement.diameter_px == pytest.approx(22.125)
    assert placement.ellipse_count == 5
    assert placement.circle_count == 1


def test_fixed_focal_keeps_metadata_and_fits_positions():
    report, balls = setup_scene()
    result = joint_calibration(report, balls, fix_focal=True)
    assert result.intrinsics.matrix == report.intrinsics.matrix
    assert result.focal_scale_std == 0
    assert result.radial_k1_std > 0
    assert [s.distance_m for s in result.shots] == pytest.approx(
        [11, 13, 15, 17], abs=0.001
    )
    report, balls = setup_scene(scale=1.05)
    fixed = joint_calibration(report, balls, fix_focal=True)
    assert fixed.intrinsics.matrix == report.intrinsics.matrix
    assert fixed.shots[0].distance_std_m > 0


@pytest.mark.parametrize("bad", [0, 1, 2, 3])
def test_single_inconsistent_placement_keeps_original_indices(bad):
    report, balls = setup_scene()
    balls[bad].diameter_px *= 1.65
    result = joint_calibration(report, balls)
    assert result.status == "estimated" and result.rejected_observations == [bad]
    assert result.observations == balls
    for i, (shot, expected) in enumerate(
        zip(result.shots, [11, 13, 15, 17], strict=True)
    ):
        if i == bad:
            assert shot.reason == "joint_fit_failed" and shot.distance_m is None
            assert result.diameter_residuals_px[i] is None
        else:
            assert shot.distance_m == pytest.approx(expected, abs=0.001)


@pytest.mark.parametrize("fixed", [True, False])
def test_projected_joint_covariance_and_shared_diameter_bias(fixed):
    report, balls = setup_scene()
    result = joint_calibration(report, balls, fix_focal=fixed)
    for shot in result.shots:
        block = np.asarray(shot.calibration_covariance)
        bias = np.asarray(shot.diameter_sensitivity)
        assert block.shape == (10, 10) and bias.shape == (10,)
        np.testing.assert_allclose(block, block.T, atol=1e-10)
        assert np.linalg.eigvalsh(block - np.outer(bias, bias)).min() > -1e-10
        assert block[6, 6] == pytest.approx(result.focal_scale_std**2)
        axis = np.array(shot.origin_m)[[0, 2]] / shot.distance_m
        assert axis @ block[-2:, -2:] @ axis == pytest.approx(shot.distance_std_m**2)
        assert "calibration_covariance" not in shot.model_dump()
        assert "diameter_sensitivity" not in shot.model_dump()


@pytest.mark.parametrize(
    "position,recoverable", [((12, 2, -23), True), ((0, 1.22, -24), False)]
)
def test_missing_metadata_needs_focal_information(position, recoverable):
    from strikevision.schemas import PoseEstimate, UnavailableIntrinsics

    report, balls = setup_scene(position=position)
    report.image_width, report.image_height = 1920, 1080
    report.solution = PoseEstimate(status="unavailable", reason="missing_intrinsics")
    report.intrinsics = UnavailableIntrinsics(reason="missing_35mm_equivalent")
    result = joint_calibration(report, balls)
    if recoverable:
        assert result.intrinsics.matrix[0][0] == pytest.approx(1000, abs=0.1)
        assert [s.distance_m for s in result.shots] == pytest.approx(
            [11, 13, 15, 17], abs=0.001
        )
    else:
        assert result.status == "unavailable" and result.reason == "ill_conditioned"
        assert not result.shots


def test_reject_incorrect_focal_prior_despite_low_goal_residual():
    report, balls = setup_scene(position=(12, 2, -23), scale=1.5)
    assert report.solution.pose.reprojection_rmse_px < 1.5
    result = joint_calibration(report, balls)
    assert result.status == "estimated"
    assert result.intrinsics.matrix[0][0] == pytest.approx(1000, abs=0.1)
    assert [s.distance_m for s in result.shots] == pytest.approx(
        [11, 13, 15, 17], abs=0.001
    )
    # A weaker perspective reveals the discrepancy but cannot resolve it.
    report, balls = setup_scene(position=(6, 2, -23), scale=2)
    result = joint_calibration(report, balls)
    assert result.reason == "ill_conditioned" and not result.shots
