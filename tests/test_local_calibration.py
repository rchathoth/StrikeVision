from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
from PIL import Image, ImageDraw
from test_pose import K, project

from strikevision.schemas import (
    CalibrationReport,
    EstimatedIntrinsics,
    GoalReport,
    Opening,
    PoseEstimate,
    ShotEvent,
    StationaryBall,
    UnavailableIntrinsics,
)
from strikevision.workflows import local_calibration as local


def _base(intrinsics=K):
    return CalibrationReport(
        goal_width_m=7.32,
        goal_height_m=2.44,
        goal_status="unstable",
        opening=None,
        intrinsics=intrinsics,
        solution=PoseEstimate(status="unavailable", reason="missing_opening"),
    )


def _event(number, start):
    return ShotEvent(
        shot_id=number,
        track_id=number,
        setup=StationaryBall(
            first_frame=start, last_frame=start + 5, center=(200, 300)
        ),
        origin_px=(200, 300),
        last_rest_frame=start + 5,
        last_rest_s=(start + 5) / 30,
        contact_s=(start + 5.5) / 30,
        first_motion_frame=start + 6,
        first_motion_s=(start + 6) / 30,
        confirmed_frame=start + 9,
        observations=[],
        last_observed_frame=start + 18,
        last_observed_s=(start + 18) / 30,
        end_reason="track_lost",
        review_end_frame=start + 18,
    )


def test_rotated_clip_recovers_both_static_views_in_one_pass(tmp_path, monkeypatch):
    # Diagonal full-size opening, reflected across the image for the second view.
    image = Image.new("RGB", (640, 400), "green")
    draw = ImageDraw.Draw(image)
    draw.polygon([(149, 256), (148, 134), (537, 120), (536, 274)], fill="white")
    draw.polygon(
        [(157, 256), (157, 142), (529, 128), (528, 274), (528, 300), (157, 300)],
        fill="green",
    )
    path = tmp_path / "switch.mov"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30)
        stream.codec_context.width, stream.codec_context.height = 400, 640
        stream.set_display_rotation(90)
        for upright in (image, image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)):
            for _ in range(19):
                out.mux(
                    stream.encode(
                        av.VideoFrame.from_image(
                            upright.transpose(Image.Transpose.ROTATE_270)
                        )
                    )
                )
        out.mux(stream.encode())

    opened, converted = [], []
    original, convert = local.open_video, local._frame

    def track_open(*args, **kwargs):
        opened.append(args[0])
        return original(*args, **kwargs)

    def track_conversion(index, raw):
        converted.append(index)
        return convert(index, raw)

    monkeypatch.setattr(local, "open_video", track_open)
    monkeypatch.setattr(local, "_frame", track_conversion)
    base = _base(
        EstimatedIntrinsics(
            width=640, height=400, matrix=((500, 0, 320), (0, 500, 200), (0, 0, 1))
        )
    )
    events = [_event(1, 0), _event(2, 10), _event(3, 19)]
    result = local.local_calibrations(path, base, events)
    assert opened == [path]
    assert converted == sorted(set(converted))
    assert len(converted) < len(events) * 10
    assert set(result) == {1, 3}
    assert base.goal_status == "unstable" and base.opening is None
    for i, x in [(1, 3), (3, -3)]:
        report = result[i]
        assert report.goal_status == "candidate"
        assert report.intrinsics == base.intrinsics
        assert report.solution.status == "estimated"
        assert report.solution.pose.position_m == pytest.approx((x, 1.4, -9), abs=0.18)
        assert 0 <= report.corner_jitter_px < 1


def test_reject_drift_and_unverified_anchors_preserve_ambiguous_pose(
    tmp_path, monkeypatch
):
    events = [_event(i, i * 20) for i in range(4)]
    rgb = np.empty((1080, 1920, 3), np.uint8)
    corners, _ = project((0, 1.6, -35))

    def detections(*args, **kwargs):
        for event in events:
            for i, frame in enumerate(local._indices(event)):
                offset = 0
                if event.shot_id == 0 and 4 <= i <= 6:
                    offset = 40  # Sustained change even though all anchors agree.
                elif event.shot_id == 1 and i == 9:
                    offset = 40  # Majority agrees but final measurement does not.
                elif event.shot_id == 2:
                    offset = i * 1.5  # Gradual drift.
                detection = GoalReport(
                    width=1920,
                    height=1080,
                    status="candidate",
                    candidate_count=1,
                    opening=Opening.from_polygon(corners + [offset, 0]),
                )
                yield SimpleNamespace(index=frame), rgb, detection

    monkeypatch.setattr(local, "detect_frames", detections)
    reports = local.local_calibrations(tmp_path / "unused.mov", _base(), events)
    assert set(reports) == {3}
    assert reports[3].solution.status == "ambiguous"
    assert reports[3].solution.pose is None
    assert len(reports[3].solution.alternatives) == 2


def test_skip_unnecessary_video_passes(tmp_path):
    path = tmp_path / "missing.mov"
    assert local.local_calibrations(path, _base(), []) == {}
    missing = _base(UnavailableIntrinsics(reason="missing_35mm_equivalent"))
    assert local.local_calibrations(path, missing, [_event(1, 0)]) == {}
    stable = _base()
    stable.goal_status = "candidate"
    assert local.local_calibrations(path, stable, [_event(1, 0)]) == {}


def test_sparse_session_consensus_cannot_cover_a_shift_within_one_shot(monkeypatch):
    events = [_event(i, i * 20) for i in range(3)]
    rgb = np.empty((1080, 1920, 3), np.uint8)
    corners, _ = project((6, 2, -23))
    shifted, _ = project((-6, 2, -23))
    base = _base()
    base.goal_status = "candidate"
    base.opening = Opening.from_polygon(corners)

    def detections(*args, **kwargs):
        for event in events:
            for i, frame in enumerate(local._indices(event)):
                change = event.shot_id == 1 and i >= 4 or event.shot_id == 2
                report = GoalReport(
                    width=1920,
                    height=1080,
                    status="candidate",
                    candidate_count=1,
                    opening=Opening.from_polygon(shifted if change else corners),
                )
                yield SimpleNamespace(index=frame), rgb, report

    monkeypatch.setattr(local, "detect_frames", detections)
    views = local.local_calibrations(Path("unused.mov"), base, events)
    assert 0 not in views
    assert views[1].goal_status == "unstable"
    assert views[1].solution.pose is None
    assert views[2].solution.pose.position_m == pytest.approx((-6, 2, -23), abs=0.01)


def test_local_recovery_without_embedded_focal(monkeypatch):
    base = _base(UnavailableIntrinsics(reason="missing_35mm_equivalent"))
    base.image_width, base.image_height = 1920, 1080
    corners, _ = project((5, 2, -10))
    rgb = np.empty((1080, 1920, 3), np.uint8)
    event = _event(1, 0)

    def detections(*args, **kwargs):
        for index in local._indices(event):
            yield (
                SimpleNamespace(index=index),
                rgb,
                GoalReport(
                    width=1920,
                    height=1080,
                    status="candidate",
                    candidate_count=1,
                    opening=Opening.from_polygon(corners),
                ),
            )

    monkeypatch.setattr(local, "detect_frames", detections)
    view = local.local_calibrations(Path("unused.mov"), base, [event])[1]
    assert view.intrinsics.method == "goal_geometry"
    assert view.solution.pose.position_m == pytest.approx((5, 2, -10), abs=0.01)
