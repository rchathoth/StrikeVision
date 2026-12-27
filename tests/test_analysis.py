from pathlib import Path

import pytest
from test_foot import _retrieval
from test_segmentation import _frames, _launch
from test_trajectory import _shot

from strikevision.schemas import PoseEstimate, ShotReport
from strikevision.segmentation import segment_shots
from strikevision.workflows import analysis


def test_wrist_confirmed_pickup_excluded_from_denominators():
    event, poses = _retrieval()
    candidates = ShotReport(frame_count=82, shots=[event])
    assert analysis.analyze_shots(candidates).summary.outcomes.total == 1
    result = analysis.analyze_shots(candidates, poses=poses)
    assert result.retrieval_ids == [1]
    assert len(candidates.shots) == 1
    assert result.shots == []
    assert result.summary.conversion.eligible_count == 0


def test_unstable_view_requires_independent_local_evidence():
    event, camera, _ = _shot()
    candidates = ShotReport(frame_count=55, shots=[event])
    unstable = camera.model_copy(
        update={
            "goal_status": "unstable",
            "opening": None,
            "solution": PoseEstimate(status="unavailable", reason="missing_opening"),
        }
    )
    withheld = analysis.analyze_shots(candidates, unstable)
    assert withheld.shots[0].reasons["calibration"] == "unstable"
    assert withheld.summary.outcomes.unknown == 1
    local = analysis.analyze_shots(candidates, unstable, local_views={1: camera})
    assert local.shots[0].outcome == "goal"
    assert local.shots[0].local_calibration == camera
    assert local.shots[0].local_joint.status == "estimated"
    assert local.joint is None


def test_subminimum_frame_rate_retains_events_and_withholds_measurements():
    frames = _frames([100] * 15 + _launch(25), fps=25)
    report = analysis.analyze_shots(segment_shots(frames))
    assert report.shots[0].reasons == {"timing": "below_30_fps"}
    assert report.summary.outcomes.unknown == 1


def test_reject_warped_track_and_invalid_equipment():
    _, calibration, _ = _shot()
    report = segment_shots(_frames([100] * 30 + _launch()))
    with pytest.raises(ValueError, match="dimensions"):
        analysis.analyze_shots(report, calibration)
    with pytest.raises(ValueError, match="diameter"):
        analysis.analyze_shots(report, ball_diameter_m=-1)


def test_pose_worker_failure_does_not_discard_ball_results(monkeypatch):
    monkeypatch.setattr(
        analysis, "track_video", lambda *_: _frames([100] * 30 + _launch())
    )
    monkeypatch.setattr(analysis, "calibrate_video", lambda *args, **kwargs: None)
    result = analysis.analyze_source(
        Path("session.mov"), None, pose_model=Path("missing-model.task")
    )
    assert result.summary.outcomes.unknown == 1
    assert result.warnings and "missing-model" in result.warnings[0]
    assert result.shots[0].foot == "unknown"
