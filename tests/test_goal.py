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
    diagnostics = json.loads((debug / "diagnostics.json").read_text())
    attempts = diagnostics["attempts"]
    assert sum("score" in a for a in attempts) == report["candidate_count"]
    if report["opening"]:
        (selected,) = [a for a in attempts if a["decision"] == "selected"]
        assert selected["quad"] == list(report["opening"].values())
        assert all(edge["support"] >= 0.80 for edge in selected["boundaries"])
    for name in ("segments.png", "opening.png", "merged.png", "candidates.png"):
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


def test_fragmented_frame(tmp_path):
    parts = [
        [(100, 300), (100, 120), (235, 120)],
        [(252, 120), (389, 120)],
        [(405, 120), (540, 120), (540, 196)],
        [(540, 210), (540, 300)],
    ]
    report = run_goal(tmp_path, parts)
    assert report["status"] == "candidate"
    np.testing.assert_allclose(
        list(report["opening"].values()),
        [(104, 124), (536, 124), (536, 300), (104, 300)],
        atol=6,
    )


def test_unsupported_gap(tmp_path):
    parts = [[(100, 300), (100, 120), (240, 120)], [(400, 120), (540, 120), (540, 300)]]
    assert run_goal(tmp_path, parts)["status"] == "not_found"


def test_refinement(tmp_path):
    run_goal(tmp_path, [FRONT])
    data = json.loads((tmp_path / "debug" / "diagnostics.json").read_text())
    selected = next(a for a in data["attempts"] if a["decision"] == "selected")
    for edge in selected["boundaries"]:
        assert 5 <= edge["thickness_px"] <= 11
        assert edge["fit_inliers"] > 50


@pytest.mark.parametrize(
    "points",
    [
        [(200, 310), (200, 80), (310, 80), (310, 310)],
        [(100, 420), (100, 120), (540, 120), (540, 420)],
        [(100, 350), (100, 120), (540, 120), (540, 160)],
    ],
)
def test_implausible_or_clipped(tmp_path, points):
    assert run_goal(tmp_path, [points])["opening"] is None


def test_line_refinement_excludes_outliers():
    from strikevision.detection.refine import robust_fit

    positions = np.arange(100)
    offsets = 0.01 * positions - 0.3
    offsets[::4] += 5
    fit, count = robust_fit(positions, offsets)
    assert count == 75
    np.testing.assert_allclose(fit, [-0.3, 0.01], atol=1e-8)
    assert robust_fit(positions[:4], offsets[:4]) is None
