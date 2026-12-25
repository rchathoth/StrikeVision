import pytest
from evaluate_ball import score


def test_one_match_per_frame_and_negatives():
    labels = {
        "video_sha256": "clip",
        "frames": 5,
        "ignore": [3],
        "phases": {"flight": [0, 2]},
        "centers": {str(i): [0, 0] for i in range(3)},
    }
    predictions = [[[3, 4], [0, 1]], [[11, 0]], [], [[2, 3]], [[4, 4]]]
    run = {
        "video_sha256": "clip",
        "frames": [{"centers": points, "ms": 1} for points in predictions],
    }
    result = score(labels, run)
    assert result["phase_hits"] == {"flight": 1}
    assert result["mean_center_error_px"] == 1
    assert result["longest_miss_frames"] == 2
    assert result["precision"] == 1 / 4
    assert result["recall"] == 1 / 3
    run["video_sha256"] = "other"
    with pytest.raises(ValueError, match="clip"):
        score(labels, run)


def test_predictions_are_never_counted_as_observations():
    from evaluate_ball import score_track

    labels = {
        "frames": 2,
        "width": 640,
        "height": 480,
        "ignore": [],
        "centers": {"0": [5, 5], "1": [6, 6]},
        "phases": {"all": [0, 1]},
    }
    frames = [
        {
            "frame_index": i,
            "width": 640,
            "height": 480,
            "point": {"source": source, "center": [5, 5]},
        }
        for i, source in enumerate(("predicted", "crop"))
    ]
    result = score_track(labels, frames)
    assert result["prediction_errors_px"] == {0: 0}
    assert result["tp"] == result["fn"] == 1


def test_motion_and_interpolation_remain_distinct():
    from evaluate_ball import score_track

    labels = {
        "frames": 2,
        "width": 640,
        "height": 480,
        "ignore": [],
        "centers": {"0": [5, 5], "1": [6, 6]},
        "phases": {"all": [0, 1]},
    }
    frames = [
        {
            "frame_index": i,
            "width": 640,
            "height": 480,
            "point": {"source": source, "center": [5, 5]},
        }
        for i, source in enumerate(("bidirectional", "foreground"))
    ]
    result = score_track(labels, frames)
    assert result["tp"] == 0
    assert result["including_foreground"]["tp"] == 1
    assert result["prediction_errors_px"] == {0: 0}
    assert result["foreground_errors_px"][1] == pytest.approx(2**0.5)
