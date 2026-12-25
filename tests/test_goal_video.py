import json
import subprocess
import sys
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image, ImageDraw

from strikevision.detection.consensus import consensus
from strikevision.schemas.goal import GoalReport, GoalSample, Opening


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
            image = Image.new("RGB", (640, 400), "green")
            x = 50 if move and i >= 7 else 0
            if i != 6:
                ImageDraw.Draw(image).line(
                    [(100 + x, 300), (100 + x, 120), (540 + x, 120), (540 + x, 300)],
                    fill="white",
                    width=8,
                    joint="curve",
                )
            frame = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(np.rot90(np.array(image), -1)), format="rgb24"
            )
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    debug = tmp_path / "debug"
    result = subprocess.run(
        [
            str(Path(sys.executable).with_name("strikevision")),
            "goal-video",
            str(path),
            "--samples",
            "5",
            "--debug",
            str(debug),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert json.loads((debug / "goal.json").read_text()) == report
    assert [s["frame_index"] for s in report["samples"]] == [0, 3, 6, 9, 12]
    assert report["samples"][2]["detection"]["status"] == "not_found"
    assert len(list(debug.glob("frame-*.png"))) == 5
    assert report["width"] == 640 and report["height"] == 400
    assert (debug / "consensus.png").exists() == (not move)
    if move:
        assert report["status"] == "unstable"
        assert report["opening"] is None
    else:
        assert report["status"] == "candidate"
        assert report["agreeing_frames"] == [0, 3, 9, 12]
        np.testing.assert_allclose(
            list(report["opening"].values()),
            [(104, 124), (536, 124), (536, 300), (104, 300)],
            atol=3,
        )
