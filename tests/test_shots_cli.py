import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from strikevision.cli import app
from strikevision.schemas import TrackedFrame, TrackPoint
from strikevision.workflows import tracking


def missing_frame(index=0):
    return TrackedFrame(
        frame_index=index,
        timestamp_s=index / 30,
        width=640,
        height=480,
        flags=[],
        track_id=None,
        point=TrackPoint(source="missing"),
        crop_attempted=False,
    )


def test_segment_jsonl(tmp_path, monkeypatch):
    path = tmp_path / "track.JSONL"
    path.write_text("\n".join(missing_frame(i).model_dump_json() for i in range(2)))

    def unexpected_tracking(*args, **kwargs):
        pytest.fail("JSONL input must not run video tracking")

    monkeypatch.setattr(tracking, "track_video", unexpected_tracking)
    result = CliRunner().invoke(app, ["segment-shots", str(path)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["schema_version"]
    assert report["frame_count"] == 2
    assert report["shots"] == []


@pytest.mark.parametrize("bad_line", [b"not JSON", b"{}", b"\xff"])
def test_segment_invalid_jsonl_reports_line(tmp_path, bad_line):
    path = tmp_path / "bad.jsonl"
    path.write_bytes(missing_frame().model_dump_json().encode() + b"\n" + bad_line)

    result = CliRunner().invoke(app, ["segment-shots", str(path)])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert f"Shot segmentation failed: {path}, line 2:" in result.stderr


@pytest.mark.parametrize(
    "options, model, size, enabled",
    [
        ([], "debug/yolo11n-960.onnx", 960, True),
        (
            [
                "--model",
                "custom.onnx",
                "--size",
                "640",
                "--no-crops",
                "--no-bidirectional",
                "--no-background",
            ],
            "custom.onnx",
            640,
            False,
        ),
    ],
)
def test_segment_video(tmp_path, monkeypatch, options, model, size, enabled):
    path = tmp_path / "video.mp4"
    calls = []

    def track_video(source, model, size, crops, *, bidirectional, background):
        calls.append((source, model, size, crops, bidirectional, background))
        yield missing_frame()

    monkeypatch.setattr(tracking, "track_video", track_video)
    result = CliRunner().invoke(app, ["segment-shots", str(path), *options])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["frame_count"] == 1
    assert calls == [(path, Path(model), size, enabled, enabled, enabled)]
