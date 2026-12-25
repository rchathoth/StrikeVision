"""Localize physical frame edges in the neighborhood of a proposed opening."""

from dataclasses import dataclass

import numpy as np


def unit(vector):
    return vector / np.linalg.norm(vector)


def intersection(bar, post):
    """Intersect two nonparallel lines, in image coordinates."""
    direction = unit(post[1] - post[0])
    normal = np.array([-direction[1], direction[0]])
    axis = bar[1] - bar[0]
    return bar[0] + axis * ((post[0] - bar[0]) @ normal / (axis @ normal))


def robust_fit(t, offsets):
    """RANSAC in local (along, across) coordinates, then least squares on inliers."""
    if len(t) < 12:
        return None
    i, j = np.random.default_rng(0).integers(0, len(t), size=(2, 64))
    valid = np.abs(t[i] - t[j]) > 0.35 * np.ptp(t)
    i, j = i[valid], j[valid]
    if not len(i):
        return None
    slopes = (offsets[i] - offsets[j]) / (t[i] - t[j])
    intercepts = offsets[i] - slopes * t[i]
    residuals = offsets - (slopes[:, None] * t + intercepts[:, None])
    masks = np.abs(residuals) < 1.25
    mask = masks[masks.sum(axis=1).argmax()]
    if mask.mean() < 0.5 or np.ptp(t[mask]) < 0.6 * np.ptp(t):
        return None
    design = np.column_stack((np.ones(mask.sum()), t[mask]))
    fit = np.linalg.lstsq(design, offsets[mask], rcond=None)[0]
    return fit, int(mask.sum())


@dataclass
class Boundary:
    line: np.ndarray
    support: float
    thickness: float | None
    inliers: int
    extension: float

    def details(self):
        return {
            "support": self.support,
            "thickness_px": self.thickness,
            "fit_inliers": self.inliers,
            "extension_px": self.extension,
            "line": self.line.tolist(),
        }


def extend_post(edges, line, thickness, inward):
    """Follow the fitted axis below the observed segment. Stop at a sustained gap."""
    axis = unit(line[1] - line[0])
    distance = np.arange(
        1, int(np.ceil((edges.gx.shape[0] - line[1, 1]) / axis[1])) + 1
    )
    points = line[1] + distance[:, None] * axis
    strength = edges.profile(points, axis, np.arange(-2, 3))
    hits = strength.max(axis=1) >= 65
    valid = ((points >= 0) & (points < np.array(edges.gx.shape[::-1]) - 1)).all(axis=1)
    if thickness:
        # Continue across low contrast only if the tube color remains stable.
        offset = np.array([-axis[1], axis[0]]) * (-inward * thickness / 2)

        def sample(points):
            x, y = np.rint(points + offset).astype(int).T
            h, w = edges.gx.shape
            return edges.rgb[y.clip(0, h - 1), x.clip(0, w - 1)]

        reference = sample(np.linspace(*line, 48)[5:-5])
        color = np.median(reference, axis=0)
        if np.abs(reference - color).mean() < 18:
            matches = np.abs(sample(points) - color).mean(axis=1) < 28
            hits |= matches
    hits &= valid
    # Allow short gaps at a net strand or a joint, never jump to a remote edge.
    window = max(6, round(np.linalg.norm(line[1] - line[0]) * 0.04))
    count = np.convolve(np.pad(hits.astype(int), (0, window)), np.ones(window), "valid")
    stop = int(np.flatnonzero(count < 0.55 * window)[0])
    end = np.flatnonzero(hits[: stop + window // 2])
    if not len(end):
        return line, 0.0
    return np.array([line[0], points[end[-1]]]), float(distance[end[-1]])


def paired_edge(edges, line, inward, height):
    """Search both sides for a parallel edge enclosing a relatively uniform strip.

    Positive offset goes into the opening. Move inward only when the observed
    line appears to be the outside edge of the tube.
    """
    axis = unit(line[1] - line[0])
    normal = np.array([-axis[1], axis[0]]) * inward
    samples = np.linspace(*line, 96)[6:-6]
    limit = max(4, round(0.075 * height))
    offsets = np.arange(-limit, limit + 1)
    strength = edges.profile(samples, axis, offsets * inward)
    coverage = (strength >= 65).mean(axis=0)
    candidates = np.flatnonzero((np.abs(offsets) >= 3) & (coverage >= 0.45))
    if not len(candidates):
        return line, None
    # Low variation along the center of the tube separates it from net mesh.
    centers = samples[:, None, :] + offsets[candidates, None] * 0.5 * normal
    x, y = np.rint(centers).astype(int).T
    h, w = edges.gx.shape
    colors = edges.rgb[y.clip(0, h - 1), x.clip(0, w - 1)].astype(float)
    deviation = np.abs(colors - np.median(colors, axis=1, keepdims=True)).mean(
        axis=(1, 2)
    )
    scores = coverage[candidates] - np.minimum(0.55, deviation / 60)
    best = scores.argmax()
    if scores[best] < 0.38:
        return line, None
    shift = float(offsets[candidates[best]])
    return line + max(shift, 0) * normal, abs(shift)


def refine(edges, line, inward, height, *, post):
    line, thickness = paired_edge(edges, line, inward, height)
    axis = unit(line[1] - line[0])
    normal = np.array([-axis[1], axis[0]])
    length = np.linalg.norm(line[1] - line[0])
    t = np.linspace(0, length, min(384, int(length) + 1))
    samples = line[0] + t[:, None] * axis
    offsets = np.arange(-4, 5)
    strength = edges.profile(samples, axis, offsets)
    # Prefer peaks close to the proposal when several fine net edges compete.
    peak = (strength[:, 1:-1] / (1 + 0.18 * abs(offsets[1:-1]))).argmax(axis=1) + 1
    rows = np.arange(len(t))
    a, b, c = (strength[rows, peak + i] for i in (-1, 0, 1))
    good = (b >= 65) & (b >= a) & (b >= c)
    subpixel = 0.5 * (c - a) / np.maximum(2 * b - a - c, 1.0)
    fit = robust_fit(t[good], (offsets[peak] + subpixel)[good])
    inliers = 0
    if fit is not None:
        (intercept, slope), count = fit
        delta = np.array([intercept, intercept + slope * length])
        if np.max(np.abs(delta)) <= 3.5:
            line = line + delta[:, None] * normal
            inliers = count
    extension = 0.0
    if post:
        line, extension = extend_post(edges, line, thickness, inward)
    return Boundary(line, edges.coverage(*line), thickness, inliers, extension)
