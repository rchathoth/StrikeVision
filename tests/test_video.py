import json
from fractions import Fraction

import av
import numpy as np
import pytest
from typer.testing import CliRunner

from strikevision.cli import app
from strikevision.ingestion.video import read_frames
from strikevision.workflows.inspection import inspect_video


def clip(path, rate=60, ticks=(0, 1, 2, 3), rotation=0):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=rate)
        stream.set_display_rotation(rotation)
        stream.codec_context.width, stream.codec_context.height = 160, 96
        for tick in ticks:
            frame = av.VideoFrame.from_ndarray(
                np.zeros((96, 160, 3), dtype=np.uint8), format="rgb24"
            )
            frame.pts = tick
            frame.time_base = Fraction(1, rate)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    return path


@pytest.mark.parametrize("rate", [24, 30, 60, 120])
def test_rates(tmp_path, rate):
    path = clip(tmp_path / "video.mov", rate)
    report = inspect_video(path)
    assert report.effective_fps == rate
    assert report.minimum_fps_met == (rate >= 30)
    assert report.advanced_fps_met == (rate >= 60)
    assert inspect_video(path, slow_motion=True).minimum_fps_met is None


def test_gap_and_debug(tmp_path):
    path = clip(tmp_path / "video.mp4", ticks=(0, 1, 3, 4))
    original = path.read_bytes()
    debug = tmp_path / "debug"
    result = CliRunner().invoke(app, ["inspect", str(path), "--debug", str(debug)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["issues"] == {"possible_gap": 1}
    assert list(read_frames(path))[2].timestamp == Fraction(3, 60)
    assert len(list(read_frames(debug / "preview.mp4"))) == 4
    assert (debug / "intervals.png").is_file()
    assert "possible_gap" in (debug / "frames.csv").read_text()
    assert path.read_bytes() == original
    with pytest.raises(FileExistsError):
        inspect_video(path, debug=debug)


def test_invalid(tmp_path):
    path = tmp_path / "bad.mov"
    path.write_bytes(b"bad")
    result = CliRunner().invoke(app, ["inspect", str(path)])
    assert result.exit_code == 1
    assert "Inspection failed" in result.stderr


def test_rotation(tmp_path):
    path = clip(tmp_path / "portrait.mov", rotation=90)
    frame = next(read_frames(path))
    assert frame.rgb.shape == (96, 160, 3)
    assert frame.upright().shape == (160, 96, 3)
    assert inspect_video(path).rotation_ccw == 90
