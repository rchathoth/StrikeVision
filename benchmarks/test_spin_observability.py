import json

import pytest
from spin_observability import experiment, infer


@pytest.fixture(scope="module")
def report():
    return experiment()


def test_changing_velocity_recovers_spin_and_drag(report):
    truth = report["synthetic_truth"]
    for name in ("known_drag", "unknown_drag"):
        estimate = report[name]
        assert estimate["rpm"] == pytest.approx(truth["rpm"])
        assert estimate["axis"] == pytest.approx(truth["axis"])
        assert estimate["drag_per_m"] == pytest.approx(truth["drag_per_m"])
        assert estimate["residual_rms_mps2"] < 1e-10


def test_drag_and_magnus_have_distinct_observability(report):
    exact = report["known_drag"]["rpm"]
    assert report["twice_drag"]["rpm"] == pytest.approx(exact)
    assert report["twice_drag"]["residual_rms_mps2"] > 1
    assert report["twice_magnus"]["rpm"] == pytest.approx(exact / 2)
    assert report["twice_magnus"]["residual_rms_mps2"] < 1e-10


def test_unidentifiable_spin_and_reproducible_noise(report):
    assert report["single_direction"]["reason"] == "rank_deficient"
    assert report["short_arc"]["reason"] == "ill_conditioned"
    p50, p95 = report["noise"]["absolute_rpm_error_p50_p95"]
    assert 0 < p50 < p95
    assert report["noise"] == experiment()["noise"]
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match="Magnus"):
        infer([[0, 0, 1]], [[0, 0, 0]], magnus=0)
