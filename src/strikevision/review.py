"""Create local diagnostics from shot analysis and the original recording."""

from bisect import bisect_right
from collections import Counter, deque
from fractions import Fraction
from math import isfinite
from pathlib import Path

import av
from PIL import Image, ImageDraw

from .calibration.pose import GOAL_HEIGHT_M, GOAL_WIDTH_M
from .ingestion.video import Frame, frames, open_video
from .schemas import CalibrationReport, Point, ShotEvent, ShotMetrics

_BACKGROUND = "#111923"
_PANEL = "#1a2533"
_LINE = "#3d4f64"
_TEXT = "#f3f7fc"
_SECONDARY = "#b7c7da"
_OUTCOME = {"goal": "#4ee3b2", "miss": "#ff876c", "unknown": "#c1a8fa"}
_TRAIL = "#43d9ff"
_TIME_BASE = Fraction(1, 90_000)


def _point(draw, point, color, radius):
    x, y = point
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)


def _draw_placements(draw, shots, width, height):
    crossings = [
        (point, shot.outcome, shot.shot_id)
        for shot in shots
        if (point := shot.placement_m) is not None and all(map(isfinite, point))
    ]
    max_x = max((abs(x) for (x, _), _, _ in crossings), default=0)
    min_y = min((y for (_, y), _, _ in crossings), default=0)
    max_y = max((y for (_, y), _, _ in crossings), default=height)
    right = max(width * 0.6, max_x * 1.05)
    bottom = min(-height * 0.12, min_y - height * 0.05)
    top = max(height * 1.12, max_y + height * 0.05)
    scale = min(438 / (2 * right), 212 / (top - bottom))

    def pixel(x, y):
        return 271 + x * scale, 325 + ((top + bottom) / 2 - y) * scale

    draw.text((54, 160), "Goal-plane crossings", fill=_TEXT, font_size=23)
    draw.text(
        (54, 196),
        f"{len(crossings)} / {len(shots)} shots  |  X and Y in metres",
        fill=_SECONDARY,
        font_size=15,
    )
    left_post, crossbar = pixel(-width / 2, height)
    right_post, ground = pixel(width / 2, 0)
    draw.rectangle(
        (left_post, crossbar, right_post, ground),
        fill="#202f40",
        outline=_LINE,
        width=2,
    )
    draw.line((271, crossbar, 271, ground), fill=_LINE)
    positions = [pixel(*xy) for xy, _, _ in crossings]
    for i, (_, outcome, number) in enumerate(crossings):
        x, y = positions[i]
        _point(draw, (x, y), _OUTCOME[outcome], 5)
        if len(positions) <= 12 and all(
            abs(x - u) > 32 or abs(y - v) > 25
            for j, (u, v) in enumerate(positions)
            if i != j
        ):
            draw.text((x, y - 10), str(number), anchor="mb", font_size=14, fill=_TEXT)
    if not crossings:
        draw.text((54, 459), "No observed crossings", fill=_SECONDARY, font_size=15)
    else:
        draw.text(
            (54, 459), "Outline shows the goal opening", fill=_SECONDARY, font_size=15
        )


def _draw_speeds(draw, shots):
    available = [
        (index, speed, shot.outcome)
        for index, shot in enumerate(shots)
        if (speed := shot.average_speed_mps) is not None
        and isfinite(speed)
        and speed >= 0
    ]
    draw.text((561, 160), "Average ball speed", fill=_TEXT, font_size=23)
    draw.text(
        (561, 196),
        f"{len(available)} / {len(shots)} shots  |  metres per second",
        fill=_SECONDARY,
        font_size=15,
    )
    if not available:
        draw.text((561, 459), "No measured shot speeds", fill=_SECONDARY, font_size=15)
        return

    limit = max(5, max(speed for _, speed, _ in available) * 1.1)
    for index in range(5):
        y = 420 - index * 45
        draw.line((615, y, 1018, y), fill=_LINE)
        draw.text(
            (602, y),
            f"{limit * index / 4:.1f}",
            fill=_SECONDARY,
            font_size=13,
            anchor="rm",
        )
    spacing = 392 / max(1, len(shots))
    for index, speed, outcome in available:
        x = 620 + (index + 0.5) * spacing
        y = 420 - speed / limit * 180
        _point(draw, (x, y), _OUTCOME[outcome], 5)
        if spacing >= 32:
            draw.text(
                (x, 428),
                str(shots[index].shot_id),
                anchor="mt",
                font_size=14,
                fill=_SECONDARY,
            )
        if spacing >= 48:
            draw.text((x, y - 9), f"{speed:.1f}", anchor="mb", font_size=13, fill=_TEXT)
    draw.text((561, 459), "Shots in recording order", fill=_SECONDARY, font_size=15)


def _save_plot(
    path: Path, shots: list[ShotMetrics], calibration: CalibrationReport | None
):
    image = Image.new("RGB", (1080, 530), _BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((32, 30), "StrikeVision session review", fill=_TEXT, font_size=34)
    draw.text((33, 84), f"{len(shots)} shots", fill=_SECONDARY, font_size=19)
    counts = Counter(shot.outcome for shot in shots)
    for x, (outcome, color) in zip((665, 788, 911), _OUTCOME.items(), strict=True):
        _point(draw, (x, 95), color, 5)
        draw.text(
            (x + 12, 84),
            f"{outcome.title()} {counts[outcome]}",
            fill=_TEXT,
            font_size=17,
        )
    draw.rounded_rectangle((32, 134, 515, 497), radius=13, fill=_PANEL)
    draw.rounded_rectangle((539, 134, 1048, 497), radius=13, fill=_PANEL)
    width = calibration.goal_width_m if calibration else GOAL_WIDTH_M
    height = calibration.goal_height_m if calibration else GOAL_HEIGHT_M
    _draw_placements(draw, shots, width, height)
    _draw_speeds(draw, shots)
    image.save(path)


def _start(event: ShotEvent) -> int:
    return event.setup.first_frame if event.setup else event.last_rest_frame


def _trail(event: ShotEvent) -> tuple[list[int], list[Point]]:
    indices = []
    centers = []
    for frame in event.observations:
        center = frame.point.center
        if (
            center is not None
            and frame.point.source in {"full", "crop"}
            and all(map(isfinite, center))
        ):
            indices.append(frame.frame_index)
            centers.append(center)
    return indices, centers


def _draw_frame(
    frame: Frame,
    corners: list[Point],
    event: ShotEvent | None,
    metric: ShotMetrics | None,
    trail: tuple[list[int], list[Point]],
) -> Image.Image:
    image = Image.fromarray(frame.upright())
    draw = ImageDraw.Draw(image)
    width = max(2, image.width // 360)
    size = max(9, image.width // 55)
    stamp = (
        f"{float(frame.timestamp):.2f}s"
        if frame.timestamp is not None
        else f"Frame {frame.index}"
    )
    if corners:
        draw.line(corners + corners[:1], fill="#52df9a", width=width)

    if event is None:
        draw.rounded_rectangle(
            (5, 5, 12 + draw.textlength(stamp, font_size=size), 12 + size),
            3,
            fill=_BACKGROUND,
        )
        draw.text((8, 7), stamp, fill=_TEXT, font_size=size)
        return image

    indices, centers = trail
    end = bisect_right(indices, frame.index)
    start = max(0, end - 30)
    for index in range(start + 1, end):
        if indices[index] == indices[index - 1] + 1:
            draw.line((centers[index - 1], centers[index]), fill=_TRAIL, width=width)
    if end and indices[end - 1] == frame.index:
        _point(draw, centers[end - 1], _TRAIL, width + 3)
    if frame.index < event.first_motion_frame:
        phase = "Setup"
        x, y = event.origin_px
        radius = width + 4
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            outline=_TRAIL,
            width=width,
        )
    else:
        phase = "Motion" if frame.index <= event.last_observed_frame else "Review"

    outcome = metric.outcome if metric else "unknown"
    title = f"Shot {event.shot_id}  |  {outcome.title()}"
    if metric and metric.distance_m is not None:
        title += f"  |  {metric.distance_m:.1f} m"
    if metric and metric.average_speed_mps is not None:
        title += f"  |  {metric.average_speed_mps:.1f} m/s"
    contact = getattr(metric, "contact_s", event.contact_s)
    timing = f"{phase}  |  {stamp}  |  Kick {contact:.2f}s"
    longest = max(draw.textlength(label, font_size=size) for label in (title, timing))
    size = max(6, min(size, int(size * (image.width - 18) / longest)))
    labels_width = max(
        draw.textlength(label, font_size=size) for label in (title, timing)
    )
    draw.rounded_rectangle(
        (5, 5, 13 + labels_width, 15 + size * 2), radius=3, fill=_BACKGROUND
    )
    draw.text((8, 7), title, fill=_OUTCOME[outcome], font_size=size)
    draw.text((8, size + 10), timing, fill=_TEXT, font_size=size)
    return image


def _save_video(video, path, events, metrics, calibration):
    records = {shot.shot_id: shot for shot in metrics}
    trails = {event.shot_id: _trail(event) for event in events}
    pending = deque(sorted(events, key=_start))
    active = []
    opening = (
        calibration.opening
        if calibration and calibration.goal_status == "candidate"
        else None
    )
    corners = opening.polygon() if opening else []

    with (
        open_video(video, local=True) as (source, original),
        av.open(str(path), "w", options={"movflags": "+faststart"}) as output,
    ):
        rate = original.base_rate or original.average_rate or 30
        stream = output.add_stream("libx264", rate=rate)
        stream.codec_context.options = {"preset": "veryfast"}
        stream.codec_context.time_base = stream.time_base = _TIME_BASE
        step = max(1, round(1 / rate / _TIME_BASE))
        previous_tick = -step
        time_origin = None
        for frame in frames(source, original, fixed=True):
            active = [
                event for event in active if frame.index <= event.review_end_frame
            ]
            while pending and _start(pending[0]) <= frame.index:
                active.append(pending.popleft())
            # A subsequent setup may overlap the previous shot's review tail.
            event = max(
                active,
                key=lambda shot: (
                    shot.last_rest_frame <= frame.index,
                    shot.last_rest_frame
                    if shot.last_rest_frame <= frame.index
                    else -_start(shot),
                ),
                default=None,
            )
            shot_id = event.shot_id if event else None
            metric = records.get(shot_id)
            local = getattr(metric, "local_calibration", None)
            image = _draw_frame(
                frame,
                (local.opening.polygon() if local.opening else [])
                if local
                else corners,
                event,
                metric,
                trails.get(shot_id, ([], [])),
            )
            if frame.index == 0:
                stream.codec_context.width, stream.codec_context.height = image.size
                stream.codec_context.pix_fmt = (
                    "yuv444p" if any(n % 2 for n in image.size) else "yuv420p"
                )
            corrected = av.VideoFrame.from_image(image)
            tick = previous_tick + step
            if frame.timestamp is not None:
                if time_origin is None:
                    time_origin = frame.timestamp - tick * _TIME_BASE
                source_tick = round((frame.timestamp - time_origin) / _TIME_BASE)
                if source_tick > previous_tick:
                    tick = source_tick
            corrected.pts = previous_tick = tick
            corrected.time_base = _TIME_BASE
            output.mux(stream.encode(corrected))
        output.mux(stream.encode())


def save_review(
    video: Path | None,
    directory: Path,
    events: list[ShotEvent],
    metrics: list[ShotMetrics],
    calibration: CalibrationReport | None,
) -> None:
    """Write diagnostics.png and, for a video source, an upright silent review.mp4."""
    _save_plot(directory / "diagnostics.png", metrics, calibration)
    if video is not None:
        _save_video(video, directory / "review.mp4", events, metrics, calibration)
