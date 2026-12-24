from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from strikevision.detection.goal import Method, detect_goal


def inspect_goal(photo: Path, method: Method, debug: Path | None = None):
    with Image.open(photo) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    report, segments = detect_goal(np.asarray(image), method)
    if debug:
        debug.mkdir(parents=True, exist_ok=False)
        lines = image.copy()
        pen = ImageDraw.Draw(lines)
        for segment in segments:
            pen.line(
                segment.points.flatten().tolist(),
                fill="cyan" if segment.detector == Method.lsd else "orange",
                width=2,
            )
        lines.save(debug / "segments.png")
        pen = ImageDraw.Draw(image)
        if report.opening:
            corners = report.opening.polygon()
            pen.line(corners + [corners[0]], fill="lime", width=3)
            for x, y in corners:
                pen.ellipse((x - 5, y - 5, x + 5, y + 5), fill="yellow")
        image.save(debug / "opening.png")
        (debug / "goal.json").write_text(report.model_dump_json(indent=2) + "\n")
    return report
