from fractions import Fraction

import av
import numpy as np
from PIL import Image

from strikevision.ingestion.video import read_frames
from strikevision.review import save_review
from strikevision.schemas import (
    CalibrationReport,
    Opening,
    PoseEstimate,
    ShotEvent,
    ShotMetrics,
    StationaryBall,
    TrackedFrame,
    TrackPoint,
    UnavailableIntrinsics,
)


def test_review_renders_a_plot_without_source_video(tmp_path):
    save_review(None, tmp_path, [], [], None)

    with Image.open(tmp_path / "diagnostics.png") as plot:
        assert plot.format == "PNG"
        assert plot.width > 400
        assert plot.height > 250
    assert not (tmp_path / "review.mp4").exists()


def test_review_preserves_upright_frames_and_timing_with_diagnostic_overlays(tmp_path):
    source = tmp_path / "source.mov"
    with av.open(str(source), "w") as output:
        stream = output.add_stream("libx264", rate=30)
        stream.set_display_rotation(90)
        stream.codec_context.width, stream.codec_context.height = 160, 96
        for tick in (0, 1, 3, 4, 5):
            frame = av.VideoFrame.from_ndarray(
                np.zeros((96, 160, 3), dtype=np.uint8), format="rgb24"
            )
            frame.pts = tick
            frame.time_base = Fraction(1, 30)
            output.mux(stream.encode(frame))
        output.mux(stream.encode())

    events = [
        ShotEvent(
            shot_id=1,
            track_id=1,
            setup=StationaryBall(first_frame=0, last_frame=1, center=(30, 115)),
            origin_px=(30, 115),
            last_rest_frame=1,
            last_rest_s=1 / 30,
            contact_s=2 / 30,
            first_motion_frame=2,
            first_motion_s=3 / 30,
            confirmed_frame=3,
            observations=[
                TrackedFrame(
                    frame_index=index,
                    timestamp_s=(index + 1) / 30,
                    width=96,
                    height=160,
                    track_id=1,
                    point=TrackPoint(source="full", center=center),
                    crop_attempted=False,
                    flags=[],
                )
                for index, center in [(2, (44, 112)), (3, (57, 108))]
            ],
            last_observed_frame=3,
            last_observed_s=4 / 30,
            end_reason="track_lost",
            review_end_frame=4,
        )
    ]
    metrics = [
        ShotMetrics(shot_id=1, placement_m=(0, 1), average_speed_mps=15, outcome="goal")
    ]
    calibration = CalibrationReport(
        goal_width_m=7.32,
        goal_height_m=2.44,
        goal_status="candidate",
        opening=Opening.from_polygon([(20, 55), (76, 55), (76, 90), (20, 90)]),
        intrinsics=UnavailableIntrinsics(reason="missing_35mm_equivalent"),
        solution=PoseEstimate(status="unavailable", reason="missing_intrinsics"),
    )
    directory = tmp_path / "review"
    directory.mkdir()
    original = source.read_bytes()
    save_review(source, directory, events, metrics, calibration)

    assert source.read_bytes() == original
    output_path = directory / "review.mp4"
    with av.open(str(output_path)) as review:
        assert len(review.streams.video) == 1
        assert len(review.streams.audio) == 0
    output_frames = list(read_frames(output_path))
    assert [frame.timestamp for frame in output_frames] == [
        Fraction(tick, 30) for tick in (0, 1, 3, 4, 5)
    ]
    assert all(frame.rotation_ccw == 0 for frame in output_frames)
    assert all(frame.rgb.shape == (160, 96, 3) for frame in output_frames)
    assert output_frames[0].rgb[55, 48, 1] > 120
    assert output_frames[0].rgb[115, 36, 2] > 120
    assert output_frames[1].rgb[112, 44, 2] < 20
    assert output_frames[2].rgb[112, 44, 2] > 120
    assert output_frames[4].rgb[109:112, 48:53, 2].max() > 100
    with Image.open(directory / "diagnostics.png") as plot:
        assert np.any(np.all(np.asarray(plot) == (78, 227, 178), axis=2))
