import json
import math

import av
import numpy as np
import pytest
import render_session as renderer
from PIL import Image

from strikevision.ingestion.camera import read_camera_metadata


@pytest.mark.parametrize(
    "camera", [renderer.DEFAULT, renderer.Camera.orbit(30, 0.75, 30, 800)]
)
def test_encoded_sphere_session(tmp_path, camera):
    texture = tmp_path / "white.png"
    Image.new("RGB", (80, 80), "white").save(texture)
    video = tmp_path / "fixture.mov"
    renderer.write_session(video, texture, camera=camera)
    labels = json.loads(video.with_suffix(".json").read_text())
    assert [row["distance_m"] for row in labels] == [11, 13, 15, 17]
    with av.open(str(video)) as source:
        stream = source.streams.video[0]
        metadata = read_camera_metadata(video, source, stream)
        assert metadata.focal_length_35mm_equivalent_mm == pytest.approx(
            camera.focal * math.hypot(36, 24) / math.hypot(1280, 800)
        )
        assert sum(1 for _ in source.decode(video=0)) == 40

    # Compare supersampled areas to independent tangent-ray predictions.
    for i, (row, (x, z)) in enumerate(
        zip(labels, renderer.SCENE["placements_xz_m"], strict=True)
    ):
        assert (row["first_frame"], row["last_frame"]) == (10 * i, 10 * i + 9)
        p = camera.axes @ ([x, 0.11, z] - np.array(camera.position))
        depth = np.linalg.norm(p)
        theta = np.arccos(p[2] / depth)
        half_angle = np.arcsin(0.11 / depth)
        high, low = camera.focal * np.tan([theta + half_angle, theta - half_angle])
        center = renderer.PRINCIPAL + (high + low) / 2 * p[:2] / np.linalg.norm(p[:2])
        minor = 2 * camera.focal * np.tan(np.arcsin(0.11 / p[2]))
        assert row["center_px"] == pytest.approx(center, abs=0.01)
        assert row["diameter_px"] == pytest.approx(
            math.sqrt((high - low) * minor), abs=0.01
        )
    if camera == renderer.DEFAULT:
        assert labels[-1]["diameter_px"] > 35  # old circular sprite was 33 px


def test_goal_has_antialiased_inner_edges():
    field = renderer.background()
    # Integrate coverage over a three-pixel strip. At the midpoint the
    # projected edge is almost exactly between two pixel centers.
    for x in (-3, -2, -1, 0, 1, 2, 3):
        u, y = renderer.project([x, 2.44, 0])
        start = round(y) - 1
        values = field[start : start + 3, round(u), 0].astype(float)
        coverage = (values - 114) / (255 - 114)
        edge = start - 0.5 + coverage.sum()
        assert edge == pytest.approx(y, abs=0.07)


@pytest.mark.parametrize(("fps", "playback"), [(30, 30), (60, 60), (120, 30)])
def test_launch_recording_preserves_physics_when_retimed(tmp_path, fps, playback):
    from render_shots import write_shots

    path = tmp_path / "kick.mov"
    texture = tmp_path / "texture.png"
    Image.new("RGB", (80, 80), "white").save(texture)
    write_shots(path, texture, through_goal=True, fps=fps, playback_fps=playback)
    with av.open(str(path)) as source:
        timestamps = [f.pts * f.time_base for f in source.decode(video=0)]
    assert len(timestamps) == round(1.1 * fps)
    capture = np.array(timestamps, dtype=float) * playback / fps
    assert np.diff(capture) == pytest.approx(np.full(len(timestamps) - 1, 1 / fps))
    assert capture[round(0.9 * fps) - 1] - capture[
        round(0.4 * fps) - 1
    ] == pytest.approx(0.5)
