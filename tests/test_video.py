import json
from fractions import Fraction
from struct import pack, pack_into, unpack_from

import av
import numpy as np
import pytest
from typer.testing import CliRunner

from strikevision.cli import app
from strikevision.ingestion.camera import _track_tags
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
    add_track_meta(path, camera_meta("back camera 2.22mm", "14"))
    frame = next(read_frames(path))
    assert frame.rgb.shape == (96, 160, 3)
    assert frame.upright().shape == (160, 96, 3)
    report = inspect_video(path)
    assert report.rotation_ccw == 90
    assert (report.width, report.height) == (160, 96)
    k = report.intrinsics
    assert (k.height, k.width) == frame.upright().shape[:2]
    np.testing.assert_allclose(np.asarray(k.matrix)[:, 2], [48, 80, 1])


def box(kind, payload):
    return pack(">I4s", len(payload) + 8, kind) + payload


def camera_meta(lens, equivalent):
    entries = [
        ("unrelated", "ignore"),
        ("camera.lens_model", lens),
        ("camera.focal_length.35mm_equivalent", equivalent),
        ("camera.lens_irisfnumber", "F2.20"),
    ]
    keys = pack(">II", 0, len(entries))
    items = b""
    for index, (key, value) in enumerate(entries, 1):
        keys += box(b"mdta", f"com.apple.quicktime.{key}".encode())
        data = box(b"data", pack(">II", 1, 0) + value.encode())
        items = box(pack(">I", index), data) + items  # reverse key order
    return box(b"meta", box(b"keys", keys) + box(b"ilst", items))


def add_track_meta(path, meta):
    # The synthetic MOV has one video track and stores moov after the media.
    data = bytearray(path.read_bytes())
    movie = data.index(b"moov") - 4
    track = data.index(b"trak", movie) - 4
    assert data.index(b"mdat") < movie
    for start in (movie, track):
        size = unpack_from(">I", data, start)[0]
        pack_into(">I", data, start, size + len(meta))
    data[track + size : track + size] = meta
    path.write_bytes(data)


def test_iphone_inspect(tmp_path):
    path = clip(tmp_path / "iphone.MOV")
    lens = "iPhone 16 back dual wide camera 2.22mm f/2.2"
    add_track_meta(path, camera_meta(lens, "14"))
    original = path.read_bytes()
    result = CliRunner().invoke(app, ["inspect", str(path)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["schema_version"] == "1.2"
    assert report["physical_focal_length_mm"] == 2.22
    assert report["focal_length_35mm_equivalent_mm"] == 14
    intrinsics = report["intrinsics"]
    assert intrinsics["status"] == "estimated"
    assert intrinsics["method"] == "35mm_equivalent_diagonal"
    np.testing.assert_allclose(
        intrinsics["matrix"], [[60.37603, 0, 80], [0, 60.37603, 48], [0, 0, 1]]
    )
    assert report["camera"]["com.apple.quicktime.camera.lens_model"] == lens
    assert report["camera"]["com.apple.quicktime.camera.lens_irisfnumber"] == "F2.20"
    assert (
        report["camera"]["com.apple.quicktime.camera.focal_length.35mm_equivalent"]
        == "14"
    )
    assert "com.apple.quicktime.unrelated" not in report["camera"]
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "meta, physical, equivalent",
    [
        (b"", None, None),
        (camera_meta("iPhone 16 f/1.6", "26.00mm"), None, 26),
        (camera_meta("back camera 6.765 mm f/1.78", "unknown"), 6.765, None),
        (camera_meta("back camera 0mm f/2.2", "-1"), None, None),
        (box(b"meta", pack(">I4s", 9999, b"keys")), None, None),
    ],
)
def test_optional_focal_lengths(tmp_path, meta, physical, equivalent):
    path = clip(tmp_path / "video.mov")
    add_track_meta(path, meta)
    report = inspect_video(path)
    assert report.physical_focal_length_mm == physical
    assert report.focal_length_35mm_equivalent_mm == equivalent
    if equivalent is None:
        assert report.intrinsics.status == "unavailable"
        assert report.intrinsics.reason == "missing_35mm_equivalent"
        assert report.intrinsics.matrix is None
    else:
        assert report.intrinsics.status == "estimated"
    assert report.frame_count == 4


def test_camera_metadata_matches_track_id():
    def track(track_id, equivalent):
        header = box(b"tkhd", pack(">IQQI", 1 << 24, 0, 0, track_id))
        return box(b"trak", header + camera_meta("camera", equivalent))

    movie = track(2, "52") + track(7, "14")
    data = pack(">I4sQ", 1, b"moov", 16 + len(movie)) + movie
    key = "com.apple.quicktime.camera.focal_length.35mm_equivalent"
    assert _track_tags(data, 7)[key] == "14"
    assert _track_tags(data, 1) == {}
    assert _track_tags(data[:-1], 7) == {}


def test_calibrate_video_cli(tmp_path):
    from PIL import Image, ImageDraw

    # Full-size opening projected at f=500 px from (3, 1.4, -9) m, looking at
    # (0, 1.22, 0). Draw the frame outside the rounded opening in upright pixels.
    image = Image.new("RGB", (640, 400), "green")
    draw = ImageDraw.Draw(image)
    draw.polygon([(149, 256), (148, 134), (537, 120), (536, 274)], fill="white")
    draw.polygon(
        [(157, 256), (157, 142), (529, 128), (528, 274), (528, 300), (157, 300)],
        fill="green",
    )
    path = tmp_path / "diagonal.mov"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30)
        stream.codec_context.width, stream.codec_context.height = 400, 640
        stream.set_display_rotation(90)
        for _ in range(5):
            frame = av.VideoFrame.from_image(
                image.transpose(Image.Transpose.ROTATE_270)
            )
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    equivalent = 500 * np.hypot(36, 24) / np.hypot(640, 400)
    add_track_meta(path, camera_meta("back camera", str(equivalent)))
    debug = tmp_path / "calibration"
    result = CliRunner().invoke(
        app, ["calibrate", str(path), "--samples", "3", "--debug", str(debug)]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report == json.loads((debug / "calibration.json").read_text())
    assert report["goal_status"] == "candidate"
    assert report["intrinsics"]["width"] == 640
    assert report["solution"]["status"] == "estimated"
    pose = report["solution"]["pose"]
    np.testing.assert_allclose(pose["position_m"], [3, 1.4, -9], atol=0.15)
    assert pose["reprojection_rmse_px"] < 1


@pytest.mark.parametrize("ticks", [(0, 1, 2, 4, 6, 8, 10), (0, 1, 3, 4, 6, 7, 9, 10)])
def test_repeated_cadence_is_not_an_isolated_gap(tmp_path, ticks):
    path = clip(tmp_path / "vfr.mov", ticks=ticks)
    report = inspect_video(path)
    assert report.issues["variable_cadence"] >= 1
    decoded = list(read_frames(path))
    assert all(not frame.flags for frame in decoded)
    assert [frame.timestamp for frame in decoded] == [Fraction(t, 60) for t in ticks]


def test_gap_near_a_cadence_change(tmp_path):
    path = clip(tmp_path / "vfr-gap.mov", ticks=(0, 1, 2, 4, 6, 13, 15, 17))
    assert [f.index for f in read_frames(path) if "possible_gap" in f.flags] == [5]


def test_decode_discontinuities_and_damage():
    from types import SimpleNamespace

    from strikevision.ingestion.video import frames

    def packet(pts):
        def decode():
            if pts == "broken":
                raise av.error.InvalidDataError(1, "bad packet")
            raw = av.VideoFrame(24, 16)
            raw.time_base = Fraction(1, 30)
            raw.pts = pts
            return [raw]

        return SimpleNamespace(decode=decode, is_corrupt=False)

    values = [0, 1, "broken", 2, None, 4, 4, 3]
    source = SimpleNamespace(demux=lambda stream: map(packet, values))
    decoded = list(frames(source, None))
    assert [f.index for f in decoded] == list(range(7))
    assert decoded[2].flags == ["decode_error"]
    assert decoded[3].flags == ["missing_timestamp"]
    assert decoded[5].flags == decoded[6].flags == ["non_increasing_timestamp"]
    values.append("broken")
    truncated = list(frames(source, None))
    assert len(truncated) == len(decoded)
    assert "decode_error" in truncated[-1].flags


def test_validate_all_frame_geometry():
    from types import SimpleNamespace

    from strikevision.ingestion.video import fixed_geometry

    def raw(rotation, width=640):
        return SimpleNamespace(rotation=rotation, width=width, height=480)

    assert len(list(fixed_geometry([raw(-90), raw(270)]))) == 2
    for change in [raw(0), raw(-90, 641), raw(-90, 0), raw(89)]:
        with pytest.raises(ValueError):
            list(fixed_geometry([raw(-90), change]))


def test_supplied_capture_time_scale(tmp_path):
    path = clip(tmp_path / "slow.mov", rate=30)
    report = inspect_video(path, capture_time_scale=0.25)
    assert report.effective_fps == 30 and report.effective_capture_fps == 120
    assert report.capture_time_scale == 0.25
    assert report.advanced_fps_met
    with pytest.raises(ValueError):
        inspect_video(path, slow_motion=True, capture_time_scale=0.25)


def test_variable_geometry_marks_each_transition(monkeypatch):
    from types import SimpleNamespace

    from strikevision.ingestion import video

    def raw(i, width, rotation):
        return SimpleNamespace(
            rotation=rotation,
            width=width,
            height=16,
            pts=i,
            time_base=Fraction(1, 30),
            is_corrupt=False,
            to_ndarray=lambda format: np.zeros((16, width, 3), dtype=np.uint8),
        )

    sequence = [
        raw(0, 32, 0),
        raw(1, 32, 180),
        raw(2, 32, -180),
        raw(3, 24, 180),
        raw(4, 32, 0),
    ]
    monkeypatch.setattr(video, "_decode_packets", lambda *args: iter(sequence))
    with pytest.raises(ValueError, match="orientation"):
        list(video.frames(None, None))
    decoded = list(video.frames(None, None, fixed=False))
    assert [f.index for f in decoded if f.flags == ["geometry_change"]] == [1, 3, 4]
    sequence.append(raw(5, 32, 17))
    with pytest.raises(ValueError, match="rotation"):
        list(video.frames(None, None, fixed=False))
