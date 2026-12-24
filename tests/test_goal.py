"""Exercise the photo CLI separately from the video decoder's FFmpeg libraries."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

FRONT = [(100, 300), (100, 120), (540, 120), (540, 300)]


def run_goal(tmp_path, structures, method="lsd"):
    image = Image.new("RGB", (640, 400), "green")
    for points in structures:
        ImageDraw.Draw(image).line(points, fill="white", width=8, joint="curve")
    path = tmp_path / "scene.png"
    image.save(path)
    debug = tmp_path / "debug"
    result = subprocess.run(
        [
            str(Path(sys.executable).with_name("strikevision")),
            "goal",
            str(path),
            "--method",
            method,
            "--debug",
            str(debug),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert report == json.loads((debug / "goal.json").read_text())
    for name in ("segments.png", "opening.png"):
        with Image.open(debug / name) as overlay:
            assert overlay.size == image.size
    return report


@pytest.mark.parametrize("method", ["lsd", "hough", "both"])
def test_opening(tmp_path, method):
    report = run_goal(tmp_path, [FRONT], method)
    assert report["status"] == "candidate"
    np.testing.assert_allclose(
        list(report["opening"].values()),
        [(104, 124), (536, 124), (536, 300), (104, 300)],
        atol=3,
    )


def test_perspective(tmp_path):
    report = run_goal(tmp_path, [[(100, 300), (120, 100), (520, 130), (540, 280)]])
    np.testing.assert_allclose(
        list(report["opening"].values()),
        [(123, 104), (517, 134), (536, 279), (103, 299)],
        atol=4,
    )


@pytest.mark.parametrize("structures", [[], [FRONT[:-1]]])
def test_missing_evidence(tmp_path, structures):
    report = run_goal(tmp_path, structures)
    assert report["status"] == "not_found"
    assert report["opening"] is None


def test_ambiguous(tmp_path):
    structures = [
        [(x, 250), (x, 150), (x + 200, 150), (x + 200, 250)] for x in (40, 400)
    ]
    report = run_goal(tmp_path, structures)
    assert report["status"] == "ambiguous"
    assert report["opening"] is None
