"""Refit the four-placement synthetic session with controlled observation swaps."""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from strikevision.calibration.joint import joint_calibration
from strikevision.calibration.pose import estimate_pose
from strikevision.schemas import (
    CalibrationReport,
    EstimatedIntrinsics,
    Opening,
    StationaryBall,
)


def mask_diameter(size):
    """Equal-area diameter of the actual integer mask pasted by the renderer."""
    d = round(size)
    mask = Image.new("L", (d, d))
    ImageDraw.Draw(mask).ellipse((0, 0, d - 1, d - 1), fill=255)
    return 2 * math.sqrt(np.count_nonzero(mask) / math.pi)


def diagnose(data):
    # Rebuild the look-at camera independently of the solver's projection.
    camera = np.array(data["camera_m"])
    forward = data["target_m"] - camera
    forward /= np.linalg.norm(forward)
    right = np.cross([0, 1, 0], forward)
    right /= np.linalg.norm(right)
    axes = np.array([right, np.cross(right, forward), forward])
    width, height = data["image_size"]
    f = data["focal_px"]
    principal = np.array([width, height]) / 2
    k = EstimatedIntrinsics(
        width=width,
        height=height,
        matrix=((f, 0, width / 2), (0, f, height / 2), (0, 0, 1)),
    )
    w, h = data["goal_m"]
    goal = np.array([[-w / 2, h, 0], [w / 2, h, 0], [w / 2, 0, 0], [-w / 2, 0, 0]])
    q = (goal - camera) @ axes.T
    corners = principal + f * q[:, :2] / q[:, 2:]

    xz = np.array(data["placements_xz_m"])
    r = data["ball_diameter_m"] / 2
    xyz = np.column_stack((xz[:, 0], np.full(len(xz), r), xz[:, 1]))
    x, y, z = ((xyz - camera) @ axes.T).T
    centers = principal + f * np.column_stack((x / z, y / z))
    sprite = 2 * f * r / z
    masks = [mask_diameter(d) for d in sprite]
    # Tangent rays in the radial plane give the major axis and ellipse center.
    rho = np.hypot(x, y)
    angle = np.arctan2(rho, z)
    half = np.arcsin(r / np.hypot(rho, z))
    outer, inner = f * np.tan(angle + half), f * np.tan(angle - half)
    ellipse = principal + ((outer + inner) / (2 * rho))[:, None] * np.column_stack(
        (x, y)
    )
    minor = 2 * f * np.tan(np.arcsin(r / z))
    sphere = np.sqrt((outer - inner) * minor)

    def fit(goal_pixels, ball_pixels, diameters):
        opening = Opening.from_polygon(goal_pixels)
        report = CalibrationReport(
            goal_width_m=w,
            goal_height_m=h,
            goal_status="candidate",
            opening=opening,
            intrinsics=k,
            solution=estimate_pose(opening, k),
            corner_jitter_px=data["corner_jitter_px"],
        )
        balls = [
            StationaryBall(
                first_frame=10 * i, last_frame=10 * i + 5, center=c, diameter_px=d
            )
            for i, (c, d) in enumerate(zip(ball_pixels, diameters, strict=True))
        ]
        result = joint_calibration(report, balls, ball_diameter_m=2 * r)
        if not result.pose or any(s.distance_m is None for s in result.shots):
            raise ValueError(f"Fit unavailable: {result.reason or result.shots}")
        errors = np.array([s.distance_m for s in result.shots]) - np.linalg.norm(
            xz, axis=1
        )
        return {
            "errors_m": errors.tolist(),
            "bias_m": float(errors.mean()),
            "mae_m": float(np.abs(errors).mean()),
            "height_m": result.pose.position_m[1],
            "focal_px": result.intrinsics.matrix[0][0],
        }

    g, c, d = data["opening_px"], data["centers_px"], data["diameters_px"]
    experiments = {
        "observed": fit(g, c, d),
        "exact_goal_only": fit(corners, c, d),
        "exact_centers_only": fit(g, centers, d),
        "mask_sizes_only": fit(g, c, masks),
        "sprite_sizes_only": fit(g, c, sprite),
        "exact_goal_and_centers": fit(corners, centers, d),
        "ideal_sprites": fit(corners, centers, sprite),
        "ideal_spheres": fit(corners, ellipse, sphere),
        **{
            name: fit(g, c, sizes)
            for name, sizes in data["replay_diameters_px"].items()
        },
    }
    return {
        "mask_px": masks,
        "sprite_px": sprite.tolist(),
        "sphere_px": sphere.tolist(),
        "measured_px": d,
        "fits": experiments,
    }


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("synthetic_bias.json").read_text())
    print(json.dumps(diagnose(data), indent=2))
