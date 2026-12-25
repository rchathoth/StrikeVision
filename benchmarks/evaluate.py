"""Measure goal proposals against manually estimated inside corners at native size."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from strikevision.detection.goal import Method, detect_goal


def measure(prediction, reference):
    if isinstance(prediction, str):
        return {"status": prediction}
    errors = np.linalg.norm(np.array(prediction) - reference, axis=1)
    height = np.linalg.norm(reference[[3, 2]] - reference[[0, 1]], axis=1).mean()
    return {
        "status": "candidate",
        "corners": prediction,
        "error_px": errors.tolist(),
        "mean_px": float(errors.mean()),
        "max_px": float(errors.max()),
        "mean_pct_height": float(100 * errors.mean() / height),
    }


def summarize(rows):
    hits = [r for r in rows if r["status"] == "candidate"]
    summary = {"candidates": len(hits), "total": len(rows)}
    if hits:
        summary.update(
            mean_px=float(np.mean([r["mean_px"] for r in hits])),
            max_px=max(r["max_px"] for r in hits),
            mean_pct_height=float(np.mean([r["mean_pct_height"] for r in hits])),
        )
    return summary


def panel(source, photo, label, result, reference):
    image = ImageOps.contain(source, (520, 344))
    scale = np.array(image.size) / source.size
    color = "#ff9157" if label == "Before" else "#35ff94"
    tile = Image.new("RGB", (536, 398), "#101924")
    pen = ImageDraw.Draw(image)
    if "corners" in result:
        points = [tuple(p) for p in np.array(result["corners"]) * scale]
        pen.line(points + points[:1], fill=color, width=3)
        detail = f"{result['mean_px']:.2f} px mean error"
    else:
        detail = result["status"].replace("_", " ")
    for x, y in reference * scale:
        pen.ellipse((x - 5, y - 5, x + 5, y + 5), outline="black", width=3)
        pen.ellipse((x - 4, y - 4, x + 4, y + 4), outline="#ffe25a", width=2)
    tile.paste(image, ((536 - image.width) // 2, 45 + (344 - image.height) // 2))
    pen = ImageDraw.Draw(tile)
    pen.text(
        (12, 12), f"{photo}   /   {label}", fill=color, font=ImageFont.load_default(19)
    )
    pen.text(
        (522, 14), detail, fill="white", anchor="rt", font=ImageFont.load_default(17)
    )
    return tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dataset = json.loads(Path(__file__).with_name("goals.json").read_text())
    sheet = Image.new("RGB", (1072, 398 * len(dataset)), "#101924")
    results = {}
    diagnostics = {}
    resized = {}
    for i, row in enumerate(dataset):
        name = row["photo"]
        path = args.photos / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected image content for {path}")
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        if list(image.size) != row["size"]:
            raise ValueError(f"Unexpected dimensions for {path}")
        reference = np.array(row["corners"])
        # Perturb resolution without counting variants as additional photos.
        for scale in (0.5, 0.75, 1.25):
            variant = image.resize(tuple(round(s * scale) for s in image.size))
            report, _ = detect_goal(np.asarray(variant))
            prediction = report.status
            if report.opening:
                native = (
                    np.array(report.opening.polygon()) + 0.5
                ) * image.size / variant.size - 0.5
                prediction = native.tolist()
            resized.setdefault(scale, {})[name] = measure(prediction, reference)
        for method in Method:
            trace = {} if method == Method.lsd else None
            report, _ = detect_goal(np.asarray(image), method, diagnostics=trace)
            prediction = report.opening.polygon() if report.opening else report.status
            before = measure(row["baseline"][method], reference)
            after = measure(prediction, reference)
            results.setdefault(method, {})[name] = {"before": before, "after": after}
            if method == Method.lsd:
                diagnostics[name] = trace
                sheet.paste(
                    panel(image, name, "Before", before, reference), (0, i * 398)
                )
                sheet.paste(
                    panel(image, name, "After", after, reference), (536, i * 398)
                )
    summary = {
        method: {
            stage: summarize([r[stage] for r in photos.values()])
            for stage in ["before", "after"]
        }
        for method, photos in results.items()
    }
    summary["lsd_resized"] = {
        scale: summarize(list(photos.values())) for scale, photos in resized.items()
    }
    args.output.mkdir(parents=True, exist_ok=False)
    sheet.save(args.output / "comparison.jpg", quality=95, subsampling=0)
    (args.output / "metrics.json").write_text(
        json.dumps(
            {"summary": summary, "photos": results, "lsd_resized": resized}, indent=2
        )
        + "\n"
    )
    (args.output / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
