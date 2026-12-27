import json
import sys

import pytest
from evaluate_analysis import Reference, evaluate, main
from pydantic import ValidationError

from strikevision.session import summarize
from strikevision.workflows.analysis import AnalysisReport, AnalyzedShot


def _shot(time, shot_id=100, **values):
    return AnalyzedShot(
        shot_id=shot_id,
        contact_s=time,
        contact_interval_s=(time - 0.01, time + 0.01),
        first_motion_frame=1,
        last_observed_frame=4,
        review_end_frame=4,
        segment_end="end_of_stream",
        effective_fps=60,
        **values,
    )


def _report(*shots):
    return AnalysisReport(
        frame_count=100,
        ball_diameter_m=0.22,
        calibration=None,
        joint=None,
        shots=list(shots),
        summary=summarize(list(shots)),
        retrieval_ids=[],
    )


def test_evaluation_matches_contacts_with_dropped_extra_and_unlabeled_shots():
    truth = [
        Reference(contact_s=3, outcome="miss", foot="right", peak_speed_mps=22),
        Reference(
            contact_s=1, outcome="goal", foot="left", distance_m=10, placement_m=(0, 1)
        ),
        Reference(contact_s=2, outcome="unknown"),
        Reference(contact_s=4),
        Reference(contact_s=5, outcome="unknown"),
        Reference(contact_s=6, outcome="miss", distance_m=15),
        Reference(contact_s=7, outcome="goal"),
        Reference(contact_s=8, outcome="unknown"),
    ]
    result = evaluate(
        truth,
        _report(
            _shot(7.01),
            _shot(9, 101, outcome="miss", distance_m=1),
            _shot(3.01, 102, outcome="goal"),
            _shot(
                0.97,
                103,
                outcome="goal",
                foot="left",
                distance_m=13,
                placement_m=(3, 5),
            ),
            _shot(2.02, 104),
            _shot(4.01, 105, outcome="miss"),
            _shot(8.01, 106, outcome="miss"),
        ),
    )
    contacts = result["contacts"]
    assert (
        contacts["true_positives"],
        contacts["false_positives"],
        contacts["false_negatives"],
    ) == (
        6,
        1,
        2,
    )
    assert contacts["timing_bias_ms"] == pytest.approx(5)
    assert contacts["timing_mae_ms"] == pytest.approx(15)
    assert result["outcome"] == {
        "eligible_count": 4,
        "resolved_count": 2,
        "correct_count": 1,
        "coverage": 0.5,
        "accuracy": 0.5,
    }
    assert result["foot"]["accuracy"] == 1
    assert result["foot"]["coverage"] == 0.5
    assert result["unknown_outcome"] == {
        "eligible_count": 3,
        "matched_count": 2,
        "abstained_count": 1,
        "asserted_count": 1,
        "abstention_rate": 0.5,
    }
    numeric = result["numeric"]
    assert numeric["distance_m"] == {
        "eligible_count": 2,
        "valid_count": 1,
        "coverage": 0.5,
        "mae": 3,
    }
    assert numeric["placement_m"]["mae"] == 5
    assert numeric["peak_speed_mps"]["mae"] is None
    assert numeric["peak_speed_mps"]["coverage"] == 0
    assert numeric["curvature_m"]["coverage"] is None


def test_evaluation_maximizes_contacts_before_minimizing_timing_error():
    result = evaluate(
        [
            Reference(contact_s=0.20, distance_m=2),
            Reference(contact_s=0.10, distance_m=1),
        ],
        _report(_shot(0.13, 11, distance_m=2), _shot(0.02, 10, distance_m=1)),
    )
    assert result["contacts"]["true_positives"] == 2
    assert result["contacts"]["timing_mae_ms"] == pytest.approx(75)
    assert result["numeric"]["distance_m"]["mae"] == 0


def test_evaluation_cli_accepts_truth_then_full_analysis_report(
    tmp_path, monkeypatch, capsys
):
    truth = tmp_path / "truth.json"
    analysis = tmp_path / "analysis.json"
    truth.write_text("[]")
    analysis.write_text(_report().model_dump_json())
    monkeypatch.setattr(
        sys, "argv", ["evaluate_analysis.py", str(truth), str(analysis)]
    )
    main()

    result = json.loads(capsys.readouterr().out)
    assert result["contacts"]["timing_mae_ms"] is None
    assert result["outcome"]["coverage"] is None
    assert result["foot"]["accuracy"] is None
    assert result["unknown_outcome"]["abstention_rate"] is None
    assert result["numeric"]["flight_time_s"]["mae"] is None


@pytest.mark.parametrize(
    "invalid_values",
    [
        {"contact_s": float("nan")},
        {"placement_m": [0, float("inf")]},
        {"distance_m": -1},
    ],
)
def test_evaluation_validates_truth_and_prediction_numbers(invalid_values):
    values = {"contact_s": 1, **invalid_values}
    with pytest.raises(ValidationError):
        Reference.model_validate(values)
    time = values.pop("contact_s")
    with pytest.raises(ValidationError):
        evaluate([Reference(contact_s=1)], _report(_shot(time, **values)))


def test_uncertainty_scores_include_missing_labels_and_report_bound_failures():
    truth = [
        Reference(contact_s=i, distance_m=10, placement_m=(0, 1), flight_time_s=0.6)
        for i in (1, 2, 3)
    ]
    result = evaluate(
        truth,
        _report(
            _shot(
                1,
                distance_m=10.25,
                distance_std_m=0.2,
                placement_m=(-0.2, 1.2),
                placement_uncertainty_m=(0.1, 0.3),
                flight_time_s=0.6,
                flight_time_uncertainty_s=0.01,
            ),
            _shot(2.03, 102, distance_m=11, distance_std_m=0.3, placement_m=(0, 1)),
        ),
    )
    bounds = result["uncertainty"]
    assert bounds["distance_m"]["eligible_count"] == 3
    assert bounds["distance_m"]["valid_count"] == 2
    assert bounds["distance_m"]["within_count"] == 1
    assert bounds["contact_s"]["within_count"] == 1
    assert bounds["placement_m"]["coverage"] == pytest.approx(1 / 3)
    assert bounds["placement_m"]["within_rate"] == 0
    assert bounds["flight_time_s"]["within_rate"] == 1


def test_report_reads_v1_without_new_evidence_fields():
    report = _report(_shot(1, distance_m=10.5))
    original = report.model_dump(exclude_none=True)
    raw = report.model_dump()
    raw["schema_version"] = "1.0"
    for key in ("timing_status", "capture_time_scale", "frame_issues"):
        raw.pop(key, None)
    for key in (
        "measured_count",
        "distance_std_m",
        "pixel_sensitivity_m",
        "placement_uncertainty_m",
        "flight_time_uncertainty_s",
    ):
        raw["shots"][0].pop(key, None)
    restored = AnalysisReport.model_validate_json(json.dumps(raw))
    assert restored.shots[0].distance_m == 10.5
    assert restored.summary.model_dump(exclude_none=True) == original["summary"]
    assert restored.shots[0].distance_std_m is None
