"""Group line observations and measure continuous, oriented edge evidence."""

import cv2
import numpy as np

MIN_GRADIENT = 65
NEARBY = np.arange(-2, 3)


def perpendicular(axis):
    return np.array([-axis[1], axis[0]])


def _gradients(channel):
    smooth = cv2.GaussianBlur(channel, (3, 3), 0)
    return cv2.Sobel(smooth, cv2.CV_16S, 1, 0), cv2.Sobel(smooth, cv2.CV_16S, 0, 1)


class EdgeMap:
    def __init__(self, gray, rgb):
        self.rgb = rgb
        self.gx, self.gy = _gradients(gray)
        # Blue often separates a shaded goal from equally bright grass.
        self.bx, self.by = _gradients(rgb[:, :, 2])

    def colors(self, points):
        h, w = self.gx.shape
        x, y = np.moveaxis(np.rint(points).astype(int), -1, 0)
        return self.rgb[y.clip(0, h - 1), x.clip(0, w - 1)]

    def profile(self, samples, axis, offsets=NEARBY, *, signed=False):
        """Signed grayscale for merging, unsigned gray/blue for varying backgrounds."""
        dx, dy = axis
        h, w = self.gx.shape
        x = np.rint(samples[:, 0, None] - dy * offsets).astype(int)
        y = np.rint(samples[:, 1, None] + dx * offsets).astype(int)
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = x.clip(0, w - 1), y.clip(0, h - 1)

        def strength(gx, gy):
            u, v = gx[y, x], gy[y, x]
            normal = dx * v - dy * u
            return np.where(np.abs(normal) > 1.5 * np.abs(dx * u + dy * v), normal, 0)

        gray = strength(self.gx, self.gy)
        if signed:
            return gray  # Retain clipped border samples for segment merging.
        blue = strength(self.bx, self.by)
        return np.where(valid, np.maximum(np.abs(gray), np.abs(blue)), 0)

    def coverage(self, a, b, *, consistent=False):
        """Fraction with a nearby edge, optionally requiring consistent polarity."""
        length = np.linalg.norm(b - a)
        if length < 1:
            return 0.0
        samples = np.linspace(a, b, min(512, int(length) + 1))
        profile = self.profile(samples, (b - a) / length, signed=consistent)
        if not consistent:
            return float((profile.max(axis=1) >= MIN_GRADIENT).mean())
        positive = (profile > MIN_GRADIENT).any(axis=1)
        negative = (profile < -MIN_GRADIENT).any(axis=1)
        return float(max(positive.mean(), negative.mean()))


def _line_axes(points):
    delta = points[:, 1] - points[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    return lengths, delta / np.maximum(lengths[:, None], 1e-6)


def merge_segments(points, edges):
    """Grow longest seeds along a fixed axis to avoid chaining across parallel edges."""
    h, w = edges.gx.shape
    size = min(h, w)
    tolerance = max(1.6, size * 0.001)
    if not len(points):
        return
    lengths, directions = _line_axes(points)
    available = lengths >= max(6, size * 0.009)
    for i in np.argsort(-lengths):
        if lengths[i] < max(10, size * 0.025):
            break
        if not available[i]:
            continue
        base = points[i, 0]
        axis = directions[i]
        normal = perpendicular(axis)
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
        dx, dy = np.abs(line[1] - line[0])
        if dx < 0.12 * w and dy < 0.07 * h:
            continue
        if edges.coverage(*line, consistent=True) >= 0.65 or (
            dy > 0.12 * h and edges.coverage(*line) >= 0.80
        ):
            yield line


def supported_lines(points, edges):
    """Bridge fragments with slightly different fitted slopes using their outer endpoints."""
    lines = np.array(list(merge_segments(points, edges)))
    if not len(lines):
        return
    lengths, axes = _line_axes(lines)
    tolerance = max(3.5, min(edges.gx.shape) * 0.0015)
    for i, line in enumerate(lines):
        yield line
        normal = perpendicular(axes[i])
        aligned = np.flatnonzero(
            (np.arange(len(lines)) > i)
            & (np.abs(axes @ normal) < 0.065)
            & (np.abs((lines - line[0]) @ normal).min(axis=1) < tolerance)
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
            distance = np.abs((pts - pts[0]) @ perpendicular(axis)) / length
            if (
                distance.max() <= tolerance
                and edges.coverage(pts[0], pts[-1], consistent=True) >= 0.85
            ):
                yield pts[[0, -1]]
