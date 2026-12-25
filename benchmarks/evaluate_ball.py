"""Score single-ball detections against frame-indexed reference centers."""

import argparse
import json
from math import dist
from pathlib import Path
from statistics import mean, median


def score(labels, run, tolerance=10):
    rows = run["frames"]
    if run["video_sha256"] != labels["video_sha256"] or len(rows) != labels["frames"]:
        raise ValueError("Video does not match reference clip")
    return score_centers(labels, rows, tolerance) | {
        "mean_ms": mean(r["ms"] for r in rows),
        "median_ms": median(r["ms"] for r in rows),
    }


def score_centers(labels, rows, tolerance):
    errors = []
    false_positives = misses = gap = max_gap = 0
    matches = set()
    for index, row in enumerate(rows):
        if index in labels["ignore"]:
            gap = 0
            continue
        reference = labels["centers"].get(str(index))
        points = row["centers"]
        false_positives += len(points)
        if reference is None:
            gap = 0
            continue
        nearest = min((dist(reference, p) for p in points), default=float("inf"))
        if nearest <= tolerance:
            matches.add(index)
            errors.append(nearest)
            false_positives -= 1
            gap = 0
        else:
            gap += 1
            max_gap = max(max_gap, gap)
            misses += 1

    hits = len(matches)
    return {
        "tp": hits,
        "fp": false_positives,
        "fn": misses,
        "precision": hits / (hits + false_positives)
        if hits + false_positives
        else None,
        "recall": hits / (hits + misses) if hits + misses else None,
        "mean_center_error_px": mean(errors) if errors else None,
        "longest_miss_frames": max_gap,
        "phase_hits": {
            name: len(matches.intersection(range(start, end + 1)))
            for name, (start, end) in labels["phases"].items()
        },
    }


def score_track(labels, frames, tolerance=10):
    if len(frames) != labels["frames"]:
        raise ValueError("Incorrect track length")
    rows = []
    predictions = {}
    foreground = {}
    supported = []
    for i, row in enumerate(frames):
        if (
            row["frame_index"] != i
            or row["width"] != labels["width"]
            or row["height"] != labels["height"]
        ):
            raise ValueError("Frame alignment mismatch")
        point = row["point"]
        center = point["center"]
        measured = point["source"] in {"full", "crop"}
        rows.append({"centers": [center] if measured else []})
        motion = point["source"] == "foreground"
        supported.append({"centers": [center] if measured or motion else []})
        if motion and i not in labels["ignore"]:
            ref = labels["centers"].get(str(i))
            foreground[i] = dist(center, ref) if ref is not None else None
        if (
            point["source"] in {"predicted", "bidirectional"}
            and i not in labels["ignore"]
        ):
            ref = labels["centers"].get(str(i))
            predictions[i] = dist(center, ref) if ref else None
    return score_centers(labels, rows, tolerance) | {
        "prediction_errors_px": predictions,
        "foreground_errors_px": foreground,
        "including_foreground": score_centers(labels, supported, tolerance),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument(
        "--labels", type=Path, default=Path(__file__).with_name("free_kick.json")
    )
    parser.add_argument("--tolerance", type=float, default=10)
    args = parser.parse_args()
    reference = json.loads(args.labels.read_text())
    if args.runs.is_file():
        track = [json.loads(line) for line in args.runs.read_text().splitlines()]
        print(json.dumps(score_track(reference, track, args.tolerance)))
        raise SystemExit
    for size in (640, 960, 1280):
        run = json.loads((args.runs / f"{size}.json").read_text())
        if run["size"] != size:
            raise ValueError("Incorrect resolution")
        print(size, json.dumps(score(reference, run, args.tolerance)))
