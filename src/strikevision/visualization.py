import csv
import json
from contextlib import contextmanager
from pathlib import Path

from PIL import Image, ImageDraw

from .schemas import Method


@contextmanager
def debug_writer(directory: Path | None, rate):
    if directory is None:
        yield None
        return

    import av

    directory.mkdir(parents=True)
    with (
        (directory / "frames.csv").open("w", newline="") as log,
        av.open(str(directory / "preview.mp4"), "w") as output,
    ):
        rows = csv.writer(log)
        rows.writerow(["index", "pts", "time_s", "delta_ms", "flags"])
        stream = output.add_stream("libx264", rate=rate or 30)
        stream.codec_context.options = {"preset": "veryfast"}
        previous = None
        deltas = []

        def write(frame):
            nonlocal previous
            t = frame.timestamp
            delta = None
            if previous is not None and t is not None:
                delta = float(t - previous) * 1000
                deltas.append((frame.index, delta))
            previous = t
            stamp = f"{float(t):.6f}" if t is not None else "unknown"
            flags = " ".join(frame.flags)
            rows.writerow([frame.index, frame.pts, stamp, delta, flags])
            image = Image.fromarray(frame.upright())
            if frame.index == 0:
                stream.codec_context.width, stream.codec_context.height = image.size
                stream.codec_context.pix_fmt = (
                    "yuv444p" if any(n % 2 for n in image.size) else "yuv420p"
                )
            draw = ImageDraw.Draw(image)
            label = f"#{frame.index}   {stamp}s   {flags}"
            size = max(12, image.width // 45)
            draw.rectangle((0, 0, image.width, size + 12), fill="black")
            draw.text(
                (5, 3), label, fill="orange" if flags else "white", font_size=size
            )
            output.mux(stream.encode(av.VideoFrame.from_image(image)))

        yield write
        output.mux(stream.encode())
        if deltas:
            plot_intervals(directory / "intervals.png", deltas)


def plot_intervals(path, deltas):
    image = Image.new("RGB", (960, 280), "#101827")
    draw = ImageDraw.Draw(image)
    low = min(0, min(v for _, v in deltas))
    high = max(1, max(v for _, v in deltas))
    draw.text(
        (20, 12),
        f"Frame interval (ms)    {low:.2f} to {high:.2f}    |    Decoded frame 1 to {deltas[-1][0]}",
        font_size=17,
    )
    for index, value in deltas:
        x = 20 + 920 * index / deltas[-1][0]
        y = 255 - 200 * (value - low) / (high - low)
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="#52dfc5")
    image.save(path)


def draw_balls(rgb, report, debug):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    for ball in report.candidates:
        draw.rectangle(ball.box_xyxy, outline="orange", width=2)
        x, y = ball.center
        if ball.diameter_px:
            r = ball.diameter_px / 2
            draw.ellipse((x - r, y - r, x + r, y + r), outline="lime", width=2)
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="red")
    image.save(debug / f"frame-{report.frame_index}.png")


def save_report(path, report):
    path.write_text(report.model_dump_json(indent=2) + "\n")


def _outline(draw, corners, color, width=2):
    draw.line(corners + corners[:1], fill=color, width=width)


def draw_goal(image, segments, diagnostics, opening, debug):
    @contextmanager
    def overlay(name):
        layer = image.copy()
        yield ImageDraw.Draw(layer)
        layer.save(debug / name)

    with overlay("segments.png") as draw:
        for segment in segments:
            color = "cyan" if segment.detector == Method.lsd else "orange"
            draw.line(segment.points.ravel().tolist(), fill=color, width=2)
    with overlay("merged.png") as draw:
        for group, color in [("bars", "orange"), ("posts", "cyan")]:
            for a, b in diagnostics[group]:
                draw.line([tuple(a), tuple(b)], fill=color, width=2)
    with overlay("candidates.png") as draw:
        scored = (a for a in diagnostics["attempts"] if "score" in a)
        for item in sorted(scored, key=lambda a: a["score"]):
            color = "lime" if item["decision"] == "selected" else "orange"
            _outline(draw, list(map(tuple, item["quad"])), color)
    (debug / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    with overlay("opening.png") as draw:
        if opening:
            corners = opening.polygon()
            _outline(draw, corners, "lime", 3)
            for x, y in corners:
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="yellow")


def draw_sample(rgb, sample, debug):
    image = Image.fromarray(rgb)
    if sample.detection and sample.detection.opening:
        _outline(ImageDraw.Draw(image), sample.detection.opening.polygon(), "orange", 3)
    image.save(debug / f"frame-{sample.frame_index}.png")


def draw_consensus(result, debug):
    with Image.open(debug / f"frame-{result.agreeing_frames[0]}.png") as image:
        _outline(ImageDraw.Draw(image), result.opening.polygon(), "lime")
        image.save(debug / "consensus.png")
