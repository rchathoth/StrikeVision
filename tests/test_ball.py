import json
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from strikevision.cli import app
from strikevision.detection.ball import BallDetector, measure_ball


def test_circle_and_unreliable_edges():
    rgb = np.zeros((120, 120, 3), np.uint8)
    cv2.circle(rgb, (60, 60), 25, (255, 255, 255), -1)
    box = (36, 34, 86, 84)
    ball = measure_ball(rgb, box, 0.9)
    assert ball.measurement == "circle"
    assert ball.center == pytest.approx((60, 60), abs=0.4)
    assert ball.diameter_px == pytest.approx(50, abs=0.5)
    partial = rgb.copy()
    partial[:60] = 0
    for image in (partial, cv2.GaussianBlur(rgb, (31, 31), 8), np.zeros_like(rgb)):
        ball = measure_ball(image, box, 0.9)
        assert ball.diameter_px is None
        assert ball.center == (61, 59)
        assert ball.measurement == "weak_boundary"


@pytest.mark.parametrize(
    "box, reason",
    [
        ((0, 10, 40, 50), "clipped"),
        ((10, 10, 18, 18), "too_small"),
        ((10, 10, 60, 30), "elongated"),
    ],
)
def test_box_fallback(box, reason):
    ball = measure_ball(np.zeros((80, 80, 3), np.uint8), box, 0.8)
    assert ball.measurement == reason
    assert ball.diameter_px is None


def test_photo_cli(tmp_path, monkeypatch):
    # Portrait photo scaled by two with 160 pixels of horizontal padding.
    photo = tmp_path / "shot.png"
    Image.new("RGB", (160, 320), "red").save(photo)
    output = np.zeros((1, 84, 6), np.float32)
    output[0, :4] = np.array(
        [
            [240, 160, 40, 40],
            [241, 159, 40, 40],
            [400, 160, 40, 40],
            [320, 320, 40, 40],
            [320, 480, 40, 40],
            [50, 80, 40, 40],
        ]
    ).T
    output[0, 36] = [0.9, 0.8, 0.7, 0.4, 0.1, 0.95]
    output[0, 4, 3] = 0.8
    net = Mock()
    net.forward.return_value = output
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda _: net)
    debug = tmp_path / "review"
    result = CliRunner().invoke(
        app, ["ball", str(photo), "--model", str(photo), "--debug", str(debug)]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert [b["center"] for b in report["candidates"]] == [[40, 80], [120, 80]]
    assert json.loads((debug / "ball.json").read_text()) == report
    assert (debug / "frame-0.png").exists()
    assert net.setInput.call_args.args[0][0, :, 320, 320].tolist() == [1, 0, 0]
    net.forward.return_value = np.zeros((1, 6, 300))
    with pytest.raises(ValueError, match="COCO"):
        BallDetector(photo).detect(np.zeros((80, 80, 3), np.uint8))


def test_video_frames(monkeypatch):
    from fractions import Fraction

    from strikevision.ingestion import video
    from strikevision.workflows import ball

    rgb = np.zeros((80, 120, 3), np.uint8)
    frames = [
        video.Frame(0, 2, Fraction(2, 30), rgb, 90, []),
        video.Frame(1, None, None, rgb, 90, ["corrupt", "missing_timestamp"]),
    ]
    monkeypatch.setattr(video, "read_frames", lambda _: iter(frames))
    with patch("strikevision.workflows.ProcessPoolExecutor") as executor:
        pool = executor.return_value.__enter__.return_value
        pool.submit.return_value.result.return_value = []
        first, second = ball.video_balls(None, None, 0.25)
    assert (first.width, first.height) == (80, 120)
    assert first.timestamp_s == float(Fraction(2, 30))
    assert second.timestamp_s is None and "corrupt" in second.flags
    assert first.candidates == second.candidates == []
    pool.submit.assert_called_once()


@pytest.mark.parametrize("size", [640, 960, 1280])
def test_scaled_model_back_projection(tmp_path, monkeypatch, size):
    model = tmp_path / "model.onnx"
    model.touch()
    net = Mock()
    output = np.zeros((1, 84, 1), np.float32)
    output[0, :4, 0] = [size / 4, size / 2, size / 16, size / 16]
    output[0, 36, 0] = 0.8
    net.forward.return_value = output
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda _: net)
    detector = BallDetector(model, size=size)
    (ball,) = detector.detect(np.zeros((1080, 1920, 3), np.uint8))
    assert net.setInput.call_args.args[0].shape == (1, 3, size, size)
    assert ball.center == pytest.approx((480, 540))
    assert ball.box_xyxy == pytest.approx((420, 480, 540, 600))
