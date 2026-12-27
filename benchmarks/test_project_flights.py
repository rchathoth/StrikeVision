import json

import pytest
from project_flights import generate
from typer.testing import CliRunner

from strikevision.cli import app
from strikevision.workflows.analysis import AnalysisReport, analyze_source


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_session_from_projected_flights(tmp_path, fps):
    folder = tmp_path / "session"
    generate(folder, fps=fps)
    truth = json.loads((folder / "truth.json").read_text())
    result = CliRunner().invoke(
        app,
        [
            "analyze",
            str(folder / "track.jsonl"),
            "--poses",
            str(folder / "poses.jsonl"),
            "--calibration",
            str(folder / "calibration.json"),
        ],
    )
    assert result.exit_code == 0, result.output
    report = AnalysisReport.model_validate_json(result.stdout)
    assert report.frame_count > 6 * fps
    assert report.joint.status == "estimated"
    assert len(report.joint.observations) == 3
    assert report.summary.outcomes.total == 6
    assert report.summary.conversion.rate == 0.5
    for shot, label in zip(report.shots, truth, strict=True):
        assert shot.outcome == label["outcome"]
        assert shot.foot == label["foot"]
        assert shot.spin_rpm is None
        assert shot.contact_s == pytest.approx(label["contact_s"], abs=1 / fps)
        assert shot.distance_m == pytest.approx(label["distance_m"], abs=0.15)
        assert shot.average_speed_mps == pytest.approx(
            label["average_speed_mps"], abs=0.6
        )
        if fps < 60:
            assert shot.curvature_m is shot.peak_speed_mps is None
        else:
            assert shot.peak_speed_mps == pytest.approx(
                label["peak_speed_mps"], abs=0.7
            )
        if label["placement_m"]:
            assert shot.placement_m == pytest.approx(label["placement_m"], abs=0.12)
        if label["flight_time_s"]:
            assert shot.flight_time_s == pytest.approx(
                label["flight_time_s"], abs=0.025
            )
        else:
            assert shot.flight_time_s is None
    if fps >= 60:
        assert report.shots[2].curvature_m > 0.1
        assert report.summary.peak_speed_mps.valid_count == 6
        assert report.summary.curvature_m.valid_count == 1
    assert report.summary.flight_time_s.valid_count == 5


def test_independent_metrics_and_no_calibration(tmp_path):
    folder = tmp_path / "session"
    generate(folder)
    report = analyze_source(
        folder / "track.jsonl",
        None,
        poses=folder / "poses.jsonl",
        debug=tmp_path / "review",
    )
    assert report.summary.foot_comparison.valid_count == 6
    assert report.summary.distance_m.value is None
    assert report.summary.outcomes.unknown == 6
    assert (tmp_path / "review" / "diagnostics.png").is_file()
    for shot in report.shots:
        assert shot.reasons["calibration"] == "missing_calibration"
    retimed = analyze_source(
        folder / "track.jsonl",
        None,
        calibration=folder / "calibration.json",
        slow_motion=True,
    )
    assert all(s.reasons["timing"] == "unknown_capture_rate" for s in retimed.shots)
    assert retimed.summary.average_speed_mps.value is None


def test_retimed_source_clock_recovers_contact_pose_and_flight(tmp_path):
    folder = tmp_path / "slow"
    generate(folder, fps=120, seed=782)
    for name in ["track", "poses"]:
        path = folder / f"{name}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row["timestamp_s"] *= 4
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    truth = json.loads((folder / "truth.json").read_text())
    result = CliRunner().invoke(
        app,
        [
            "analyze",
            str(folder / "track.jsonl"),
            "--poses",
            str(folder / "poses.jsonl"),
            "--calibration",
            str(folder / "calibration.json"),
            "--capture-time-scale",
            "0.25",
        ],
    )
    assert result.exit_code == 0, result.output
    report = AnalysisReport.model_validate_json(result.stdout)
    assert report.timing_status == "supplied_capture_scale"
    assert report.capture_time_scale == 0.25
    for shot, label in zip(report.shots, truth, strict=True):
        assert shot.contact_s == pytest.approx(label["contact_s"], abs=1 / 120)
        assert shot.effective_fps == pytest.approx(120)
        assert shot.foot == label["foot"]
        assert shot.peak_speed_mps == pytest.approx(label["peak_speed_mps"], abs=0.7)
        assert shot.outcome == label["outcome"]
