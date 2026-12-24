import csv
from contextlib import contextmanager
from pathlib import Path

import av
from PIL import Image, ImageDraw

from strikevision.ingestion.video import Frame


@contextmanager
def debug_writer(directory: Path, rate):
    directory.mkdir(parents=True, exist_ok=False)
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

        def write(frame: Frame):
            nonlocal previous
            t = frame.timestamp
            delta = (
                float(t - previous) * 1000
                if previous is not None and t is not None
                else None
            )
            previous = t
            if delta is not None:
                deltas.append((frame.index, delta))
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
