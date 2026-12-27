"""Render stationary launches with matching camera metadata."""

import argparse
import math
from pathlib import Path

import av
import numpy as np
from PIL import Image
from render_session import DEFAULT, HEIGHT, WIDTH, Camera, background, render


def frames(texture, fps=60):
    field = background()
    rest, _ = render(field, texture, 0, -15, n=6)
    for dx in (0.09, 0.06):
        for _ in range(round(0.4 * fps)):
            yield rest
        # At 60 fps motion starts on frames 24 and 84. After 0.4 s of
        # motion the ball disappears so the tracker must reacquire the second placement.
        for i in range(1, round(0.4 * fps) + 1):
            step = i * 60 / fps
            rgb, _ = render(field, texture, dx * step, -15 + 0.23 * step, n=6)
            yield rgb
        for _ in range(round(0.2 * fps)):
            yield field


def through_goal_frames(texture, camera, fps=60):
    """At 60 fps, first motion at frame 24 and crossing at 53, then 3.6 m of clearance."""
    field = background(camera)
    rest, _ = render(field, texture, 0, -9, n=6, camera=camera)
    for _ in range(round(0.4 * fps)):
        yield rest
    for i in range(1, round(0.7 * fps) + 1):
        step = i * 60 / fps
        rgb, _ = render(field, texture, 0, -9 + 0.3 * step, n=6, camera=camera)
        yield rgb


def write_shots(
    path: Path, texture_path: Path, *, through_goal=False, fps=60, playback_fps=None
):
    camera = Camera((5, 1.6, -19), 2300) if through_goal else DEFAULT
    if path.suffix.lower() != ".mov" or path.exists():
        raise ValueError("Choose an unused .mov path")
    with Image.open(texture_path) as image:
        texture = np.asarray(image.convert("RGB"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w", options={"movflags": "use_metadata_tags"}) as out:
        out.metadata["com.apple.quicktime.camera.focal_length.35mm_equivalent"] = str(
            camera.focal * math.hypot(36, 24) / math.hypot(WIDTH, HEIGHT)
        )
        stream = out.add_stream("libx264", rate=playback_fps or fps)
        stream.codec_context.width, stream.codec_context.height = WIDTH, HEIGHT
        stream.codec_context.pix_fmt = "yuv420p"
        for rgb in (
            through_goal_frames(texture, camera, fps)
            if through_goal
            else frames(texture, fps)
        ):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        out.mux(stream.encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--texture", type=Path, default=Path("debug/football.jpg"))
    parser.add_argument(
        "--through-goal",
        action="store_true",
        help="One 18 m/s shot from 9 m through the center",
    )
    parser.add_argument(
        "--fps", type=int, choices=[30, 60, 120], default=60, help="Capture FPS"
    )
    parser.add_argument(
        "--playback-fps",
        type=int,
        choices=[30, 60, 120],
        help="Container FPS for a uniformly retimed recording",
    )
    args = parser.parse_args()
    write_shots(
        args.output,
        args.texture,
        through_goal=args.through_goal,
        fps=args.fps,
        playback_fps=args.playback_fps,
    )
