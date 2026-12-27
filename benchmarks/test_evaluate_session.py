import pytest
from evaluate_session import Reference, evaluate

from strikevision.schemas import (
    CalibrationReport,
    DistanceEstimate,
    DistanceReport,
    JointCalibration,
    PoseEstimate,
    StationaryBall,
    UnavailableIntrinsics,
)


def test_score_misses_and_competing_windows():
    report = DistanceReport(
        ball_diameter_m=0.22,
        stationary_ball=None,
        shot=DistanceEstimate(status="unavailable"),
        calibration=CalibrationReport(
            goal_width_m=7.32,
            goal_height_m=2.44,
            goal_status="not_found",
            opening=None,
            intrinsics=UnavailableIntrinsics(reason="missing_35mm_equivalent"),
            solution=PoseEstimate(status="unavailable"),
        ),
        joint=JointCalibration(
            status="estimated",
            observations=[
                StationaryBall(first_frame=i, last_frame=i + 5, center=(80, 80))
                for i in (0, 20, 30, 50)
            ],
            shots=[
                DistanceEstimate(status="estimated", distance_m=d)
                for d in (10, 11, 9, 12)
            ],
        ),
    )
    refs = [
        Reference(first_frame=i, last_frame=j, distance_m=11)
        for i, j in [(0, 9), (10, 19), (20, 39)]
    ]
    refs[0].diameter_px = 18.5
    refs[0].center_px = (77, 76)
    report.joint.observations[0].diameter_px = 18
    scored = evaluate(report, refs)
    assert scored["diameter"]["accepted"] == 1
    assert scored["diameter"]["bias_px"] == -0.5
    assert scored["results"][0]["center_error_px"] == 5
    assert scored["joint"] == {"accepted": 1, "bias_m": -1, "mae_m": 1, "rmse_m": 1}
    assert scored["unmatched_observations"] == 1
    assert scored["results"][1]["reason"] == "missed"
    assert scored["results"][2]["reason"] == "multiple_matches"
    with pytest.raises(ValueError, match="intervals"):
        evaluate(report, refs[::-1])
