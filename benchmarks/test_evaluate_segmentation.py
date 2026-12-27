import pytest
from evaluate_segmentation import SCENARIOS, evaluate, match_contacts


def test_match_contacts_favors_one_to_one_coverage_before_timing_error():
    assert match_contacts((0.10, 0.20), [0.13, 0.02]) == pytest.approx((-0.08, -0.07))


def test_match_contacts_uses_nearest_candidate_after_matching_count():
    assert match_contacts((1.0,), [0.94, 1.02, 1.2]) == pytest.approx((0.02,))
    assert match_contacts((1.0,), [1.2]) == ()


def test_seeded_cases_cover_all_frame_rates_and_ball_sizes():
    report = evaluate(seed=701)
    assert report == evaluate(seed=701)
    assert set(report["cases"]) == {scenario.name for scenario in SCENARIOS}
    for case in report["cases"].values():
        assert {(trial["fps"], trial["diameter_px"]) for trial in case["trials"]} == {
            (fps, size) for fps in (30, 60, 120) for size in (8, 20, 36)
        }
        assert case["contacts"] == case["true_positives"] + case["false_negatives"]
        assert case["predictions"] == case["true_positives"] + case["false_positives"]
    assert report["cases"]["straight_launch"]["true_positives"] > 0
