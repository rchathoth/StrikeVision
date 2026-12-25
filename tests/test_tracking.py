from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from strikevision.detection.width import transverse_width
from strikevision.schemas import BallCandidate, TrackedFrame, TrackPoint
from strikevision.tracking.ball import BallTracker
from strikevision.workflows.tracking import confirmed, detect_crop


def candidate(x=100, y=100, score=0.8, span=20):
    r = span / 2
    return BallCandidate(
        box_xyxy=(x - r, y - r, x + r, y + r),
        confidence=score,
        center=(x, y),
        measurement="weak_boundary",
        diameter_px=None,
    )


def seed():
    tracker = BallTracker(640, 480)
    for i in range(3):
        tracker.step(i * 0.04, [candidate(100 + 5 * i)])
    return tracker


def test_motion_association_and_expiry():
    tracker = seed()
    point = tracker.step(0.12, [candidate(116, score=0.4), candidate(220, score=0.97)])
    assert point.center == (116, 100)
    later = tracker.step(0.20, [])
    assert later.source == "predicted"
    assert later.observation is None
    assert later.center[0] > 120
    assert tracker.step(0.27, []).source == "missing"
    tracker.step(0.31, [candidate(400)])
    assert tracker.track_id == 2


@pytest.mark.parametrize("time", [None, 0.08, 0.01])
def test_bad_timing_breaks_track(time):
    tracker = seed()
    assert tracker.step(time, [candidate()]).source == "missing"
    assert tracker.step(0.12, []).source == "missing"


def test_crop_only_after_confirmation():
    tracker = BallTracker(640, 480)
    crop = Mock(return_value=[candidate(115, score=0.15)])
    tracker.step(0, [candidate()])
    assert tracker.step(0.04, [], crop).source == "missing"
    crop.assert_not_called()
    tracker = seed()
    assert tracker.step(0.12, [], crop).source == "crop"
    (box,) = crop.call_args.args
    assert box == (0, 0, 320, 320)
    assert tracker.step(0.16, [candidate(120)], crop).source == "full"
    crop.assert_called_once()


def test_crop_coordinates():
    detector = Mock()
    detector.detect.return_value = [
        candidate(20, 30),
        candidate().model_copy(update={"measurement": "clipped"}),
    ]
    rgb = np.zeros((400, 600, 3), np.uint8)
    (ball,) = detect_crop(detector, rgb, (150, 40, 470, 360))
    assert ball.center == (170, 70)
    assert ball.box_xyxy == (160, 60, 180, 80)
    assert detector.detect.call_args.args[0].shape == (320, 320, 3)


def test_buffer_rejects_short_tracks_and_keeps_frame_order():
    rows = [
        TrackedFrame(
            frame_index=i,
            timestamp_s=i / 30,
            width=640,
            height=480,
            flags=[],
            track_id=track,
            point=TrackPoint(source="full", center=(100, 100), observation=candidate()),
            crop_attempted=False,
        )
        for i, track in enumerate((1, 1, 2, 2, 2, 2, 3))
    ]
    result = list(confirmed(iter(rows)))
    assert [f.frame_index for f in result] == list(range(7))
    assert [f.track_id for f in result] == [None, None, 2, 2, 2, 2, None]
    assert result[-1].point.source == "missing"


@pytest.mark.parametrize("vertical", [True, False])
def test_transverse_width_with_directional_blur(vertical):
    rgb = np.zeros((200, 200, 3), np.uint8)
    cv2.circle(rgb, (100, 100), 20, (255, 255, 255), -1)
    image = cv2.blur(rgb, (1, 25) if vertical else (25, 1))
    velocity = (0, 900) if vertical else (900, 0)
    ball = candidate(span=65)
    assert transverse_width(image, ball, velocity) == pytest.approx(40, abs=2)
    assert transverse_width(image, ball, (0, 0)) is None
    assert transverse_width(np.zeros_like(image), ball, velocity) is None
    assert transverse_width(image, candidate(10, 10), velocity) is None
