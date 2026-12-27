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


@pytest.mark.parametrize("radius", [8.7, 13.9, 26.2])
def test_subpixel_silhouette_with_inset_panel(radius):
    y, x = np.mgrid[:120, :120]
    center = np.array([58.6, 60.35])
    mask = np.clip(radius + 0.5 - np.hypot(x - center[0], y - center[1]), 0, 1)
    rgb = mask[:, :, None] * 230 + (1 - mask[:, :, None]) * [49, 148, 76]
    rgb[((x - 58) ** 2 + (y - 60) ** 2) < (0.66 * radius) ** 2] = 25
    proposal = center + [radius * 0.13, -radius * 0.14]
    box = (*proposal - 1.1 * radius, *proposal + 1.1 * radius)
    ball = measure_ball(rgb.astype("uint8"), box, 0.8)
    assert ball.center == pytest.approx(center, abs=0.1)
    assert ball.diameter_px == pytest.approx(2 * radius, abs=0.1)


def test_tile_retry_suppresses_duplicates_and_preserves_competitors(monkeypatch):
    from strikevision.workflows import ball

    rgb = np.zeros((200, 320, 3), np.uint8)
    detector = Mock()
    monkeypatch.setattr(ball, "_detector", lambda *a: detector)

    def candidate(x):
        return measure_ball(rgb, (x - 10, 80, x + 10, 100), 0.9)

    detector.detect.side_effect = [
        [],
        [candidate(150)],
        [candidate(30), candidate(120)],
    ]
    found = ball._detect(rgb, None, 0.3, 640, 200)
    assert [b.center for b in found] == [(150, 90), (240, 90)]
    assert detector.detect.call_args.kwargs == {"threshold": 0.3}


@pytest.mark.parametrize("ratio", [1, 1.15, 1.2])
def test_chroma_ellipse_with_dark_panels(ratio):
    y, x = np.mgrid[:140, :140]
    x, y = x - 63.27, y - 64.44
    c, s = np.cos(0.42), np.sin(0.42)
    v, u = c * x + s * y, -s * x + c * y
    radius = np.hypot(v / ratio, u)
    shade = np.where((radius < 17) & (np.sin(np.arctan2(v, u) * 4) > 0.4), 16, 232)
    mask = np.clip(19.5 - radius, 0, 1)[:, :, None]
    grass = np.array([50, 151, 61], dtype=np.uint8)
    rgb = (mask * shade[:, :, None] + (1 - mask) * grass).astype(np.uint8)
    box = (44, 44, 86, 84)
    measured = measure_ball(rgb, box, 0.9)
    assert measured.measurement == "ellipse"
    assert measured.center == pytest.approx((63.27, 64.44), abs=0.1)
    assert measured.diameter_px == pytest.approx(38 * np.sqrt(ratio), abs=0.1)
    partial = np.where((x > 0)[:, :, None], rgb, grass)
    for bad in (partial, cv2.GaussianBlur(rgb, (31, 31), 6)):
        assert measure_ball(bad, box, 0.9).diameter_px is None


@pytest.mark.parametrize("radius", [4.5, 5.3, 6.5, 9])
def test_small_silhouettes_require_a_sharp_complete_rim(radius):
    y, x = np.mgrid[:80, :80]
    center = np.array([39.6, 41.25])
    coverage = np.clip(radius + 0.5 - np.hypot(x - center[0], y - center[1]), 0, 1)[
        :, :, None
    ]
    image = (coverage * 240 + (1 - coverage) * [49, 148, 76]).astype(np.uint8)
    proposal = center + [0.4, -0.3]
    box = (*proposal - radius, *proposal + radius)
    clear = measure_ball(image, box, 0.9)
    assert clear.center == pytest.approx(center, abs=0.2)
    assert clear.diameter_px == pytest.approx(2 * radius, abs=0.25)
    partial = image.copy()
    partial[x > center[0] + 0.5 * radius] = [45, 35, 40]
    for bad in [partial, cv2.GaussianBlur(image, (0, 0), 2), cv2.blur(image, (9, 1))]:
        candidate = measure_ball(bad, box, 0.9)
        assert candidate.diameter_px is None
        assert np.linalg.norm(center - candidate.center) < 1


def test_cast_shadow_preserves_small_sharp_diameter():
    y, x = np.mgrid[:80, :80]
    coverage = np.clip(11.5 - np.hypot(x - 40, y - 40), 0, 1)[:, :, None]
    background = np.where((y > 48)[:, :, None], [45, 89, 45], [74, 145, 74])
    rgb = (coverage * 240 + (1 - coverage) * background).astype(np.uint8)
    candidate = measure_ball(rgb, (29, 29, 51, 51), 0.8)
    assert candidate.diameter_px == pytest.approx(22, abs=0.25)
