"""Exercise the photo CLI separately from the video decoder's FFmpeg libraries."""

import json
import subprocess
import sys
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image, ImageDraw

from strikevision.detection.consensus import consensus
from strikevision.schemas import GoalReport, GoalSample, Opening

FRONT = [(100, 300), (100, 120), (540, 120), (540, 300)]
FRONT_OPENING = [(104, 124), (536, 124), (536, 300), (104, 300)]


def scene(structures):
    image = Image.new("RGB", (640, 400), "green")
    for points in structures:
        ImageDraw.Draw(image).line(points, fill="white", width=8, joint="curve")
    return image


def goal_cli(debug, *args):
    command = Path(sys.executable).with_name("strikevision")
    result = subprocess.run(
        [command, *args, "--debug", debug], capture_output=True, check=True
    )
    report = json.loads(result.stdout)
    assert report == json.loads((debug / "goal.json").read_text())
    return report


def run_goal(tmp_path, structures, method="lsd"):
    image = scene(structures)
    path = tmp_path / "scene.png"
    image.save(path)
    debug = tmp_path / "debug"
    report = goal_cli(debug, "goal", path, "--method", method)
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


def assert_front(report, atol=3):
    assert report["status"] == "candidate"
    corners = list(report["opening"].values())
    np.testing.assert_allclose(corners, FRONT_OPENING, atol=atol)


@pytest.mark.parametrize("method", ["lsd", "hough", "both"])
def test_opening(tmp_path, method):
    report = run_goal(tmp_path, [FRONT], method)
    assert_front(report)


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
    assert_front(report, atol=6)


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


def sample(index, offset):
    opening = None
    if offset is not None:
        opening = Opening(
            top_left=(100 + offset, 100),
            top_right=(400 + offset, 100),
            bottom_left=(100 + offset, 200),
            bottom_right=(400 + offset, 200),
        )
    detection = GoalReport(
        width=640,
        height=400,
        status="candidate" if opening else "not_found",
        candidate_count=int(opening is not None),
        opening=opening,
    )
    return GoalSample(frame_index=index, detection=detection)


@pytest.mark.parametrize(
    "offsets,status",
    [
        ([0, 0, 0, 0, 100, 100], "unstable"),
        ([0, 2, 4, 6, 8], "unstable"),
        ([None, None, None], "not_found"),
        ([0, 0], "insufficient_evidence"),
        ([0, 0, 0, None, None, None], "insufficient_evidence"),
        ([0, 1, 80, -1, None], "candidate"),
    ],
)
def test_consensus(offsets, status):
    result = consensus([sample(i, x) for i, x in enumerate(offsets)], 640, 400)
    assert result.status == status
    if status == "candidate":
        assert result.opening.top_left == (100, 100)
        assert result.agreeing_frames == [0, 1, 3]
        assert result.max_deviation_px == 1
    else:
        assert result.opening is None


def test_corrupt_or_ambiguous():
    missing = GoalSample(frame_index=0, detection=None)
    assert consensus([missing], 640, 400).status == "insufficient_evidence"
    uncertain = sample(1, None)
    uncertain.detection.status = "ambiguous"
    assert consensus([missing, uncertain], 640, 400).status == "ambiguous"


@pytest.mark.parametrize("move", [False, True])
def test_goal_video_cli(tmp_path, move):
    path = tmp_path / "goal.mov"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30)
        stream.codec_context.width, stream.codec_context.height = 400, 640
        stream.set_display_rotation(90)
        for i in range(13):
            shift = 50 if move and i >= 7 else 0
            goal = [(x + shift, y) for x, y in FRONT]
            image = scene([] if i == 6 else [goal])
            frame = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(np.rot90(np.array(image), -1)), format="rgb24"
            )
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    debug = tmp_path / "debug"
    report = goal_cli(debug, "goal-video", path, "--samples", "5")
    assert [s["frame_index"] for s in report["samples"]] == [0, 3, 6, 9, 12]
    assert report["samples"][2]["detection"]["status"] == "not_found"
    assert len(list(debug.glob("frame-*.png"))) == 5
    assert report["width"] == 640 and report["height"] == 400
    assert (debug / "consensus.png").exists() == (not move)
    if move:
        assert report["status"] == "unstable"
        assert report["opening"] is None
    else:
        assert report["agreeing_frames"] == [0, 3, 9, 12]
        assert_front(report)


def test_subpixel_opening_and_post_feet(tmp_path):
    # Integer pixel centers place the ideal color transitions half a pixel out.
    image = Image.new("RGB", (640, 400), (40, 110, 20))
    draw = ImageDraw.Draw(image)
    for box in [(100, 100, 107, 301), (532, 100, 539, 301), (100, 100, 539, 107)]:
        draw.rectangle(box, fill="white")
    path = tmp_path / "flat.png"
    image.save(path)
    result = goal_cli(tmp_path / "debug", "goal", path)
    np.testing.assert_allclose(
        list(result["opening"].values()),
        [(107.5, 107.5), (531.5, 107.5), (531.5, 301.5), (107.5, 301.5)],
        atol=0.1,
    )


@pytest.mark.parametrize(
    "offsets", [[0, 1, 2, 3, 4, 5], [0, 0, 0, 4, 4, 4], [0, 0, 5, 5, 0, 0]]
)
def test_sustained_coherent_camera_motion(offsets):
    result = consensus([sample(i, x) for i, x in enumerate(offsets)], 640, 400)
    assert result.status == "unstable" and result.opening is None


def test_majority_of_ambiguous_views():
    frames = [sample(i, 0) for i in range(5)]
    for item in frames[:3]:
        item.detection.opening = None
        item.detection.status = "ambiguous"
    result = consensus(frames, 640, 400)
    assert result.status == "ambiguous" and result.opening is None


def test_visible_corners_survive_short_crossbar_obstruction():
    from strikevision.detection.goal import detect_goal

    rgb = np.array(scene([FRONT]))
    rgb[100:140, 280:347] = [100, 40, 225]
    report, _ = detect_goal(rgb)
    assert_front(report.model_dump())
    # A bright occluder covering a foot must not become the new ground contact.
    rgb[230:327, 80:130] = [100, 40, 225]
    assert detect_goal(rgb)[0].opening is None


def test_larger_central_goal_among_competitors():
    from strikevision.detection.goal import detect_goal

    first = [(20, 245), (20, 155), (195, 155), (195, 245)]
    second = [(235, 265), (235, 135), (515, 135), (515, 265)]
    goal, _ = detect_goal(np.asarray(scene([first, second])))
    assert goal.status == "candidate" and goal.candidate_count >= 2
    assert goal.opening.top_left == pytest.approx((239, 139), abs=2)


@pytest.mark.parametrize(
    "angle,color", [(0, (244, 244, 244)), (8, (227, 42, 23)), (-9, (77, 170, 229))]
)
@pytest.mark.parametrize("style", ["paint", "support", "occlusion"])
def test_tilted_painted_goals_with_turf_lines_and_net_supports(angle, color, style):
    import cv2

    from strikevision.detection.goal import detect_goal

    rgb = np.full((400, 640, 3), [35, 142, 61], dtype=np.uint8)
    if style == "paint":
        cv2.line(rgb, (0, 304), (639, 304), (244, 244, 244), 9)
    if style == "support":
        for x in (100, 540):
            cv2.line(rgb, (x, 120), (x + 60, 270), color, 6)
        cv2.line(rgb, (160, 270), (600, 270), color, 6)
        for x in range(100, 541, 12):
            cv2.line(rgb, (x, 120), (x + 60, 270), (145, 179, 145), 1)
    cv2.polylines(rgb, [np.array(FRONT)], False, color, 8)
    if style == "occlusion":
        rgb[240:350, 75:135] = [132, 55, 155]
    rotation = cv2.getRotationMatrix2D((320, 200), angle, 1)
    rgb = cv2.warpAffine(rgb, rotation, (640, 400), borderMode=cv2.BORDER_REPLICATE)
    report, _ = detect_goal(rgb)
    if style == "occlusion":
        assert report.opening is None
    else:
        corners = np.array(
            [[104.5, 124.5, 1], [535.5, 124.5, 1], [535.5, 304.5, 1], [104.5, 304.5, 1]]
        )
        np.testing.assert_allclose(
            report.opening.polygon(), corners @ rotation.T, atol=2
        )
