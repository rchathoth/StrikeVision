"""Replay identical goal and ball detections under two focal policies."""

import argparse
import json
from pathlib import Path

import numpy as np
from evaluate_session import Reference, summarize
from pydantic import TypeAdapter
from sweep_camera import grid, refit

from strikevision.schemas import DistanceReport


def compare(rows):
    paired = [r for r in rows if all("error_m" in r[k] for k in ("fixed", "refined"))]
    result = {"total": len(rows), "paired": len(paired)}
    for k in ("fixed", "refined"):
        errors = [r[k]["error_m"] for r in paired]
        result[k] = dict(
            **summarize(errors),
            coverage=sum("error_m" in r[k] for r in rows),
            p95_abs_m=float(np.percentile(np.abs(errors), 95)) if errors else None,
            max_abs_m=max(map(abs, errors), default=None),
            mean_std_m=float(np.mean([r[k]["distance_std_m"] for r in paired]))
            if paired
            else None,
        )
    result["fixed_better"] = sum(
        abs(r["fixed"]["error_m"]) < abs(r["refined"]["error_m"]) for r in paired
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    rows = []
    for name, camera in grid():
        path = root / name
        report = DistanceReport.model_validate_json(
            (path / "run/distance.json").read_bytes()
        )
        refs = TypeAdapter(list[Reference]).validate_json(
            (path / "session.json").read_bytes()
        )
        for scale in (1, 0.99, 1.01, 0.95, 1.05):
            fixed = refit(report, refs, scale=scale, fix_focal=True)
            refined = refit(report, refs, scale=scale)
            for a, b in zip(fixed, refined, strict=True):
                rows.append(
                    {
                        "camera": name,
                        "focal_px": camera.focal,
                        "scale": scale,
                        "fixed": a,
                        "refined": b,
                    }
                )
    summary = {
        scale: compare([r for r in rows if r["scale"] == scale])
        for scale in sorted({r["scale"] for r in rows})
    }
    print(json.dumps(summary, indent=2))
    (root / "focal_comparison.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
