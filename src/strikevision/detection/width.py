"""Experimental width across motion, independent of the circle measurement."""

import cv2
import numpy as np


def transverse_width(rgb, ball, velocity):
    x1, y1, x2, y2 = ball.box_xyxy
    span = max(x2 - x1, y2 - y1)
    speed = np.linalg.norm(velocity)
    if span < 16 or speed < 5 * span or ball.measurement == "clipped":
        return None
    along = np.asarray(velocity) / speed
    normal = np.array([-along[1], along[0]])
    # Measure parallel chords on both sides of the predicted motion axis.
    offsets = np.linspace(-0.14, 0.14, 9) * span
    radii = np.arange(0.15 * span, 0.75 * span, 0.5)
    axis = np.array(ball.center) + offsets[:, None] * along
    edges = []
    for sign in (-1, 1):
        coords = axis[:, None, :] + sign * radii[None, :, None] * normal
        if (coords < 0).any() or (coords >= rgb.shape[1::-1]).any():
            return None
        strip = cv2.remap(
            rgb, coords.astype(np.float32), None, cv2.INTER_LINEAR
        ).astype(float)
        gradient = np.linalg.norm(strip[:, 4:] - strip[:, :-4], axis=2)
        peaks = gradient.argmax(axis=1)
        strong = (
            (gradient.max(axis=1) > 50) & (peaks > 0) & (peaks < gradient.shape[1] - 1)
        )
        positions = radii[peaks + 2]
        edge = np.median(positions)
        if (strong & (abs(positions - edge) <= max(1.5, 0.05 * span))).sum() < 7:
            return None
        edges.append(edge)
    width = sum(edges)
    if abs(edges[0] - edges[1]) > 0.15 * span or not 0.45 * span <= width <= 1.1 * span:
        return None
    return float(width)
