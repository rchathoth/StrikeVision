"""Native silhouette stress test, independent of detection recall and training."""

import json

import cv2
import numpy as np

from strikevision.detection.ball import measure_ball


def render(rng, diameter, effect):
    y, x = np.mgrid[:96, :96]
    center = 48 + rng.uniform(-1, 1, size=2)
    x, y = x - center[0], y - center[1]
    radius = diameter / 2
    r = np.hypot(x, y)
    angle = np.arctan2(y, x)
    grass = np.array([49, 148, 76]) if rng.random() < 0.75 else np.full(3, 60)
    shade = np.where((r < 0.72 * radius) & (np.cos(5 * angle) > 0), 24, 232)
    coverage = np.clip(0.5 + radius - r, 0, 1)[:, :, None]
    rgb = coverage * shade[:, :, None] + (1 - coverage) * grass
    if effect == "occluded":
        rgb[x > radius * 0.5] = [45, 35, 40]
    rgb = np.clip(rgb + rng.normal(0, 3, rgb.shape), 0, 255).astype(np.uint8)
    if effect == "blur":
        rgb = cv2.GaussianBlur(rgb, (0, 0), max(2, diameter / 8))
    if effect == "motion":
        n = round(diameter * 0.55)
        rgb = cv2.blur(rgb, (n + n % 2 + 1, 1))
    proposal = center + rng.uniform(-0.15, 0.15, size=2) * radius
    extent = radius * rng.uniform(0.96, 1.12)
    return rgb, (*proposal - extent, *proposal + extent), center


def evaluate():
    rng = np.random.default_rng(52)
    metrics = {}
    for sizes in [(8, 9, 10, 11), (12, 16, 20), (24, 32, 48)]:
        for effect in ["clear", "occluded", "blur", "motion"]:
            errors = []
            centers = []
            for diameter in sizes:
                for _ in range(16):
                    rgb, box, center = render(rng, diameter, effect)
                    ball = measure_ball(rgb, box, 0.9)
                    centers.append(np.linalg.norm(ball.center - center))
                    if ball.diameter_px is not None:
                        errors.append(abs(ball.diameter_px - diameter))
            metrics[f"{sizes[0]}-{sizes[-1]} {effect}"] = {
                "cases": len(centers),
                "center_mae_px": round(float(np.mean(centers)), 3),
                "diameters": len(errors),
                "diameter_mae_px": round(float(np.mean(errors)), 3) if errors else None,
            }
    return metrics


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
