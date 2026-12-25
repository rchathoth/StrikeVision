"""Group line observations and measure continuous, oriented edge evidence."""

import cv2
import numpy as np


class EdgeMap:
    def __init__(self, gray, rgb):
        self.rgb = rgb
        smooth = cv2.GaussianBlur(gray, (3, 3), 0)
        self.gx = cv2.Sobel(smooth, cv2.CV_16S, 1, 0)
        self.gy = cv2.Sobel(smooth, cv2.CV_16S, 0, 1)

        # Blue often separates a shaded goal from equally bright grass.
        blue = cv2.GaussianBlur(rgb[:, :, 2], (3, 3), 0)
        self.bx = cv2.Sobel(blue, cv2.CV_16S, 1, 0)
        self.by = cv2.Sobel(blue, cv2.CV_16S, 0, 1)

    def profile(self, samples, axis, offsets):
        """Unsigned normal contrast in a strip. Polarity can flip at the horizon."""
        dx, dy = axis
        h, w = self.gx.shape
        x = np.rint(samples[:, 0, None] - dy * offsets).astype(int)
        y = np.rint(samples[:, 1, None] + dx * offsets).astype(int)
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = x.clip(0, w - 1), y.clip(0, h - 1)

        def strength(gx, gy):
            u, v = gx[y, x], gy[y, x]
            normal = np.abs(dx * v - dy * u)
            return np.where(valid & (normal > 1.5 * np.abs(dx * u + dy * v)), normal, 0)

        return np.maximum(strength(self.gx, self.gy), strength(self.bx, self.by))

    def coverage(self, a, b):
        length = np.linalg.norm(b - a)
        if length < 1:
            return 0.0
        samples = np.linspace(a, b, min(512, int(length) + 1))
        return float(
            (
                self.profile(samples, (b - a) / length, np.arange(-2, 3)).max(axis=1)
                >= 65
            ).mean()
        )

    def support(self, a, b):
        """Fraction of samples with a nearby normal gradient of consistent sign."""
        length = np.linalg.norm(b - a)
        if length < 1:
            return 0.0
        dx, dy = (b - a) / length
        h, w = self.gx.shape
        offsets = np.arange(-2, 3)
        samples = np.linspace(a, b, min(512, int(length) + 1))
        x = np.rint(samples[:, 0, None] - dy * offsets).astype(int).clip(0, w - 1)
        y = np.rint(samples[:, 1, None] + dx * offsets).astype(int).clip(0, h - 1)
        gx, gy = self.gx[y, x], self.gy[y, x]
        normal = dx * gy - dy * gx
        threshold = np.maximum(65, 1.5 * np.abs(dx * gx + dy * gy))
        return float(
            max(
                (normal > threshold).any(axis=1).mean(),
                (normal < -threshold).any(axis=1).mean(),
            )
        )


def merge_segments(points, edges):
    """Grow longest seeds along a fixed axis to avoid chaining across parallel edges."""
    h, w = edges.gx.shape
    size = min(h, w)
    tolerance = max(1.6, size * 0.001)
    if not len(points):
        return
    delta = points[:, 1] - points[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    directions = delta / np.maximum(lengths[:, None], 1e-6)
    available = lengths >= max(6, size * 0.009)
    for i in np.argsort(-lengths):
        if lengths[i] < max(10, size * 0.025):
            break
        if not available[i]:
            continue
        base = points[i, 0]
        axis = directions[i]
        normal = np.array([-axis[1], axis[0]])
        ids = np.flatnonzero(available & (np.abs(directions @ normal) < 0.075))
        relative = points[ids] - base
        close = (np.abs(relative @ normal) <= tolerance).all(axis=1)
        ids = ids[close]
        spans = np.sort(relative[close] @ axis, axis=1)
        lo, hi = 0.0, lengths[i]
        while True:
            gap = min(0.06 * size, 0.38 * (hi - lo))
            connected = (spans[:, 0] <= hi + gap) & (spans[:, 1] >= lo - gap)
            bounds = spans[connected]
            new_lo, new_hi = bounds[:, 0].min(), bounds[:, 1].max()
            if new_lo >= lo and new_hi <= hi:
                break
            lo, hi = min(lo, new_lo), max(hi, new_hi)
        available[ids[connected]] = False
        line = base + np.array([lo, hi])[:, None] * axis
        if (
            abs(line[1, 0] - line[0, 0]) < 0.12 * w
            and abs(line[1, 1] - line[0, 1]) < 0.07 * h
        ):
            continue
        if edges.support(*line) >= 0.65 or (
            abs(line[1, 1] - line[0, 1]) > 0.12 * h and edges.coverage(*line) >= 0.80
        ):
            yield line


def supported_lines(points, edges):
    """Bridge fragments with slightly different fitted slopes using their outer endpoints."""
    lines = list(merge_segments(points, edges))
    if not lines:
        return
    pairs = np.array(lines)
    vectors = pairs[:, 1] - pairs[:, 0]
    lengths = np.linalg.norm(vectors, axis=1)
    axes = vectors / lengths[:, None]
    tolerance = max(3.5, min(edges.gx.shape) * 0.0015)
    for i, line in enumerate(lines):
        yield line
        normal = np.array([-axes[i, 1], axes[i, 0]])
        aligned = np.flatnonzero(
            (np.arange(len(lines)) > i)
            & (np.abs(axes @ normal) < 0.065)
            & (np.abs((pairs - line[0]) @ normal).min(axis=1) < tolerance)
        )
        for j in aligned:
            pts = np.vstack([line, lines[j]])
            pts = pts[np.argsort(pts @ axes[i])]
            axis = pts[-1] - pts[0]
            length = np.linalg.norm(axis)
            if length < 1.08 * max(lengths[i], lengths[j]) or length > 1.5 * (
                lengths[i] + lengths[j]
            ):
                continue
            distance = np.abs((pts - pts[0]) @ np.array([-axis[1], axis[0]])) / length
            if distance.max() <= tolerance and edges.support(pts[0], pts[-1]) >= 0.85:
                yield pts[[0, -1]]
