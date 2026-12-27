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


def test_flagged_timing_and_missing_pose_file_do_not_erase_valid_launch(tmp_path):
    rows = list(_frames([100] * 30 + _launch()))
    rows[1].flags = ["corrupt"]
    rows[2].timestamp_s = None
    rows[4].timestamp_s = rows[3].timestamp_s
    path = tmp_path / "saved.jsonl"
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    result = analysis.analyze_source(path, None, poses=tmp_path / "missing.jsonl")
    assert result.frame_issues == {
        "corrupt": 1,
        "missing_timestamp": 1,
        "non_increasing_timestamp": 1,
    }
    assert any("missing.jsonl" in w for w in result.warnings)
    assert result.summary.outcomes.total == 1
    assert result.shots[0].foot == "unknown"
    assert result.shots[0].measured_count == len(_launch())


def test_bad_event_does_not_abort_next_shot_or_pollute_calibration():
    event, camera, _ = _shot()
    damaged = event.model_copy(
        update={"last_observed_s": event.last_rest_s, "shot_id": 2}
    )
    result = analysis.analyze_shots(
        ShotReport(frame_count=112, shots=[damaged, event]), camera
    )
    assert result.summary.outcomes.total == 2
    assert result.summary.outcomes.unknown == 1
    assert result.shots[0].reasons["timing"] == "invalid_timestamps"
    assert result.shots[1].outcome == "goal"
    assert result.shots[1].distance_std_m > 0


def test_invalid_clock_and_unknown_slow_motion_are_explicit(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.touch()
    for factor in [0, -1, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="scale"):
            analysis.analyze_source(path, None, capture_time_scale=factor)
    with pytest.raises(ValueError, match="slow-motion"):
        analysis.analyze_source(path, None, capture_time_scale=0.5, slow_motion=True)
    report = analysis.analyze_source(path, None, slow_motion=True)
    assert report.timing_status == "unknown_capture_rate"
    assert report.capture_time_scale is None
    assert report.warnings
    assert report.summary.conversion.coverage is None


def test_non_unique_setup_does_not_lock_in_first_bad_diameter():
    event, camera, _ = _shot()
    damaged = event.model_copy(deep=True)
    damaged.shot_id = 2
    damaged.setup.diameter_px *= 2
    other = event.model_copy(update={"shot_id": 3})
    fit, indices = analysis._refine(camera, [damaged, event, other], 0.22)
    assert len(fit.observations) == 1
    assert fit.observations[0].diameter_px == pytest.approx(event.setup.diameter_px)
    assert indices[1] == indices[3]
    assert fit.status == "estimated"


def test_joint_distance_collects_placements_even_without_initial_focal(monkeypatch):
    from test_distance import frame
    from test_joint import setup_scene

    from strikevision.schemas import UnavailableIntrinsics
    from strikevision.workflows import distance

    report, balls = setup_scene(position=(10, 2, -23))
    report.image_width, report.image_height = report.image_size
    report.intrinsics = UnavailableIntrinsics(reason="missing_35mm_equivalent")
    report.solution = PoseEstimate(status="unavailable", reason="missing_intrinsics")

    def rows(*args, **kwargs):
        for i, b in enumerate(balls):
            for j in range(10):
                sample = frame(i * 10 + j, b.center[0])
                sample.candidates[0].center = b.center
                sample.candidates[0].diameter_px = b.diameter_px
                yield sample

    monkeypatch.setattr(distance, "calibrate_video", lambda *a, **kw: report)
    monkeypatch.setattr(distance, "video_balls", rows)
    result = distance.shooting_distance(Path("example.mov"), Path("model"), joint=True)
    assert result.stationary_ball is not None
    assert len(result.joint.observations) == 4
    assert result.shot.distance_m == pytest.approx(11, abs=0.01)


def test_conflicting_repeat_sizes_leave_center_without_unjustified_depth():
    first, camera, _ = _shot()
    second = first.model_copy(deep=True)
    second.shot_id = 2
    second.setup.diameter_px *= 1.5
    for events in ([first, second], [second, first]):
        fit, indices = analysis._refine(camera, events, 0.22)
        assert indices == {1: 0, 2: 0}
        assert fit.reason == "no_reliable_diameter"
        assert fit.observations[0].diameter_px is None
        assert fit.observations[0].center == first.setup.center


def test_geometry_changes_keep_segments_but_never_reuse_wrong_camera(tmp_path):
    _, camera, _ = _shot()
    first = list(_frames([100] * 30 + _launch()))
    second = list(_frames([100] * 30 + _launch()))
    for row in first:
        row.width, row.height = camera.image_size
    for row in second:
        row.frame_index += len(first)
        row.timestamp_s += len(first) / 60
    second[0].flags = ["geometry_change"]
    calibration = tmp_path / "camera.json"
    calibration.write_text(camera.model_dump_json())
    track = tmp_path / "session.jsonl"
    track.write_text("".join(r.model_dump_json() + "\n" for r in first + second))
    report = analysis.analyze_source(track, None, calibration=calibration)
    assert report.frame_issues["geometry_change"] == 1
    assert report.frame_issues.get("changed_geometry") is None
    assert len(report.shots) == 2
    assert all(s.distance_m is None for s in report.shots)
    assert any("geometry" in w for w in report.warnings)


def test_high_cadence_after_crossing_cannot_unlock_peak_for_slow_flight():
    # Same measured arc, with the acquisition rate doubling twice after
    # passage. Preserve all timestamps and renumber only the decoded frames.
    event, camera, _ = _shot(fps=120, duration=0.9)
    event.observations = [
        r for i, r in enumerate(event.observations) if i % 4 == 3 or i >= 64
    ]
    for i, r in enumerate(event.observations, 1):
        r.frame_index = event.last_rest_frame + i
    event.last_rest_s = event.observations[0].timestamp_s - 1 / 30
    event.first_motion_s = event.observations[0].timestamp_s
    event.last_observed_frame = event.observations[-1].frame_index
    report = analysis.analyze_shots(ShotReport(frame_count=64, shots=[event]), camera)
    shot = report.shots[0]
    assert shot.outcome == "goal" and shot.average_speed_mps is not None
    assert shot.effective_fps == pytest.approx(30)
    assert shot.peak_speed_mps is None
    assert report.summary.peak_speed_mps.eligible_count == 0
