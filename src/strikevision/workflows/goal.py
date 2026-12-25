import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from strikevision.detection.goal import Method, detect_goal


def inspect_goal(photo: Path, method: Method, debug: Path | None = None):
    with Image.open(photo) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    diagnostics = {} if debug else None
    report, segments = detect_goal(np.asarray(image), method, diagnostics=diagnostics)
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
        stages = image.copy()
        pen = ImageDraw.Draw(stages)
        for group, color in [("bars", "orange"), ("posts", "cyan")]:
            for a, b in diagnostics[group]:
                pen.line([tuple(a), tuple(b)], fill=color, width=2)
        stages.save(debug / "merged.png")
        candidates = image.copy()
        pen = ImageDraw.Draw(candidates)
        for item in sorted(diagnostics["attempts"], key=lambda a: a.get("score", 0)):
            if "score" in item:
                corners = [tuple(p) for p in item["quad"]]
                pen.line(
                    corners + corners[:1],
                    fill="lime" if item["decision"] == "selected" else "orange",
                    width=2,
                )
        candidates.save(debug / "candidates.png")
        (debug / "diagnostics.json").write_text(
            json.dumps(diagnostics, indent=2) + "\n"
        )
        pen = ImageDraw.Draw(image)
        if report.opening:
            corners = report.opening.polygon()
            pen.line(corners + [corners[0]], fill="lime", width=3)
            for x, y in corners:
                pen.ellipse((x - 5, y - 5, x + 5, y + 5), fill="yellow")
        image.save(debug / "opening.png")
        (debug / "goal.json").write_text(report.model_dump_json(indent=2) + "\n")
    return report
