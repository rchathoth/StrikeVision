"""Localize physical frame edges in the neighborhood of a proposed opening."""

from dataclasses import dataclass

import numpy as np

from .edges import MIN_GRADIENT, perpendicular


def unit(vector):
    return vector / np.linalg.norm(vector)


def intersection(bar, post):
    """Intersect two nonparallel lines, in image coordinates."""
    direction = unit(post[1] - post[0])
    normal = perpendicular(direction)
    axis = bar[1] - bar[0]
    return bar[0] + axis * ((post[0] - bar[0]) @ normal / (axis @ normal))


def robust_fit(t, offsets):
    """RANSAC in local (along, across) coordinates, then least squares on inliers."""
    if len(t) < 12:
        return None
    i, j = np.random.default_rng(0).integers(0, len(t), size=(2, 64))
    span = np.ptp(t)
    valid = np.abs(t[i] - t[j]) > 0.35 * span
    i, j = i[valid], j[valid]
    if not len(i):
        return None
    slopes = (offsets[i] - offsets[j]) / (t[i] - t[j])
    intercepts = offsets[i] - slopes * t[i]
    residuals = offsets - (slopes[:, None] * t + intercepts[:, None])
    masks = np.abs(residuals) < 1.25
    mask = masks[masks.sum(axis=1).argmax()]
    if mask.mean() < 0.5 or np.ptp(t[mask]) < 0.6 * span:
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
    hits = edges.profile(points, axis).max(axis=1) >= MIN_GRADIENT
    valid = ((points >= 0) & (points < np.array(edges.gx.shape[::-1]) - 1)).all(axis=1)
    if thickness:
        # Continue across low contrast only if the tube color remains stable.
        offset = perpendicular(axis) * (-inward * thickness / 2)

        reference = edges.colors(np.linspace(*line, 48)[5:-5] + offset)
        color = np.median(reference, axis=0)
        if np.abs(reference - color).mean() < 18:
            hits |= np.abs(edges.colors(points + offset) - color).mean(axis=1) < 28
    hits &= valid
    # Allow short gaps at a net strand or a joint, never jump to a remote edge.
    window = max(6, round(np.linalg.norm(line[1] - line[0]) * 0.04))
    count = np.convolve(np.pad(hits.astype(int), (0, window)), np.ones(window), "valid")
    stop = int(np.flatnonzero(count < 0.55 * window)[0])
    end = np.flatnonzero(hits[: stop + window // 2])
    if not len(end):
        return line, 0.0
    return np.array([line[0], points[end[-1]]]), float(distance[end[-1]])


def _post_foot(edges, line, thickness, inward):
    """Locate the tube-to-ground transition along the post, inside both edges."""
    axis = unit(line[1] - line[0])
    across = -inward * perpendicular(axis)
    # The last supported Sobel pixel can be past the true end. Look on
    # both sides of it, requiring a consistent step across the tube.
    offsets = np.arange(-6, 7)
    strip = line[1] + thickness * np.linspace(0.3, 0.7, 5)[:, None] * across
    pixels = np.rint(strip[:, None] + offsets[:, None] * axis)
    colors = edges.colors(pixels).astype(float)
    above = np.median(colors[:, :3], axis=1)
    below = np.median(colors[:, -3:], axis=1)
    change = below - above
    contrast = np.linalg.norm(change, axis=1)
    # Interpolate the half-contrast crossing in actual sampled coordinates.
    level = ((colors - above[:, None]) * change[:, None]).sum(axis=2)
    level /= np.maximum(contrast[:, None] ** 2, 1)
    steps = (level[:, :-1] < 0.5) & (level[:, 1:] >= 0.5)
    rows = np.flatnonzero((contrast > 65) & (steps.sum(axis=1) == 1))
    if len(rows) < 4:
        return line
    j = steps[rows].argmax(axis=1)
    fraction = (0.5 - level[rows, j]) / (level[rows, j + 1] - level[rows, j])
    t = (pixels - line[1]) @ axis
    ends = t[rows, j] + fraction * (t[rows, j + 1] - t[rows, j])
    if np.ptp(ends) > 2 or abs(np.median(ends)) > 4:
        return line
    return np.array([line[0], line[1] + np.median(ends) * axis])


def paired_edge(edges, line, inward, height):
    """Search both sides for a parallel edge enclosing a relatively uniform strip.

    Positive offset goes into the opening. Move inward only when the observed
    line appears to be the outside edge of the tube.
    """
    axis = unit(line[1] - line[0])
    normal = perpendicular(axis) * inward
    samples = np.linspace(*line, 96)[6:-6]
    limit = max(4, round(0.075 * height))
    offsets = np.arange(-limit, limit + 1)
    strength = edges.profile(samples, axis, offsets * inward)
    coverage = (strength >= MIN_GRADIENT).mean(axis=0)
    candidates = np.flatnonzero((np.abs(offsets) >= 3) & (coverage >= 0.45))
    if not len(candidates):
        return line, None
    # Low variation along the center of the tube separates it from net mesh.
    centers = samples + offsets[candidates, None, None] * 0.5 * normal
    colors = edges.colors(centers).astype(float)
    deviation = np.abs(colors - np.median(colors, axis=1, keepdims=True)).mean(
        axis=(1, 2)
    )
    scores = coverage[candidates] - np.minimum(0.55, deviation / 60)
    best = scores.argmax()
    if scores[best] < 0.38:
        return line, None
    shift = float(offsets[candidates[best]])
    return line + max(shift, 0) * normal, abs(shift)


def _fit_line(edges, line, *, precise):
    delta = line[1] - line[0]
    length = np.linalg.norm(delta)
    axis = delta / length
    normal = perpendicular(axis)
    t = np.linspace(0, length, min(384, int(length) + 1))
    samples = line[0] + t[:, None] * axis
    offsets = np.arange(-4, 5)
    strength = edges.profile(samples, axis, offsets)
    # Prefer peaks close to the proposal when several fine net edges compete.
    middle = strength[:, 1:-1]
    if precise:
        middle = middle * (middle >= strength[:, :-2]) * (middle >= strength[:, 2:])
    peak = (middle / (1 + 0.18 * abs(offsets[1:-1]))).argmax(axis=1) + 1
    rows = np.arange(len(t))
    a, b, c = (strength[rows, peak + i] for i in (-1, 0, 1))
    good = (b >= MIN_GRADIENT) & (b >= a) & (b >= c)
    subpixel = 0.5 * (c - a) / np.maximum(2 * b - a - c, 1.0)
    # EdgeMap.profile samples integer pixels. Anchoring the interpolated
    # peak to the floating proposal instead would preserve its rounding bias.
    measured = offsets[peak] + subpixel
    if precise:
        pixels = np.rint(samples + offsets[peak, None] * normal)
        measured = (pixels - line[0]) @ normal + subpixel
    fit = robust_fit(t[good], measured[good])
    inliers = 0
    if fit is not None:
        (intercept, slope), count = fit
        delta = np.array([intercept, intercept + slope * length])
        if np.max(np.abs(delta)) <= 3.5:
            line = line + delta[:, None] * normal
            inliers = count
    return line, inliers


def refine(edges, line, inward, height, *, post):
    line, thickness = paired_edge(edges, line, inward, height)
    line, inliers = _fit_line(edges, line, precise=False)
    extension = 0.0
    if post:
        line, extension = extend_post(edges, line, thickness, inward)
    return Boundary(line, edges.coverage(*line), thickness, inliers, extension)


def localize(edges, quad):
    """Remeasure only the selected opening, preserving proposal ranking."""
    tl, tr, br, bl = quad.astype(float)
    bar, _ = _fit_line(edges, np.array([tl, tr]), precise=True)
    posts = []
    for line, inward in ((np.array([tl, bl]), -1), (np.array([tr, br]), 1)):
        line, count = _fit_line(edges, line, precise=True)
        paired, thickness = paired_edge(
            edges, line, inward, np.linalg.norm(line[1] - line[0])
        )
        if count and thickness and np.array_equal(paired, line):
            line = _post_foot(edges, line, thickness, inward)
        posts.append(line)
    left, right = posts
    result = np.array(
        [intersection(bar, left), intersection(bar, right), right[1], left[1]]
    )
    if np.max(np.linalg.norm(result - quad, axis=1)) > 2:
        return quad
    return result


def tube_appearance(edges, boundary, inward):
    """Describe frame paint independently of shadow brightness."""
    axis = unit(boundary.line[1] - boundary.line[0])
    offset = -inward * perpendicular(axis) * (boundary.thickness or 3) / 2
    samples = edges.colors(np.linspace(*boundary.line, 48)[5:-5] + offset)
    color = np.median(samples, axis=0)
    return color - color.mean(), np.mean(np.abs(samples - color))


def obstructed_foot(edges, boundary, inward):
    """A foreground contour continuing across both sides can mimic a post foot."""
    if not boundary.thickness:
        return False
    top, base = boundary.line
    axis = unit(base - top)
    # Sample outside the tube so the post's own transition cannot trigger.
    across = -inward * perpendicular(axis)
    flanks = base + np.array([-0.4, 1.4])[:, None] * boundary.thickness * across
    above = edges.colors(flanks - 5 * axis).astype(float)
    below = edges.colors(flanks + 5 * axis).astype(float)
    change = below - above
    return (
        np.linalg.norm(change, axis=1).min() > 65
        and np.linalg.norm(below[0] - below[1]) < 28
    )


def painted_line(edges, left, right):
    """Find a narrow stripe joining both feet, with turf on either side."""
    if not (left.thickness and right.thickness):
        return None
    bases = np.array([left.line[1], right.line[1]])
    axes = np.array([unit(post.line[1] - post.line[0]) for post in (left, right)])
    # Sample across the entire opening. A sleeve or an advertising board can
    # also be white, but should not continue as a thin stripe between posts.
    offsets = np.arange(-2, 2.01, 0.1)
    width = np.array([left.thickness, right.thickness])
    rims = bases[:, None] + (width[:, None] * offsets)[:, :, None] * axes[:, None]
    colors = edges.colors(np.linspace(*rims, 32)[2:-2]).astype(float)
    ground = colors[:, [0, -1]]
    if np.median(np.linalg.norm(ground[:, 0] - ground[:, 1], axis=1)) > 65:
        return None
    bright = (colors.mean(axis=2) > ground.mean(axis=(1, 2))[:, None] + 65) & (
        np.ptp(colors, axis=2) < 28
    )
    strip = np.flatnonzero(bright.mean(axis=0) >= 0.8)
    if (
        not len(strip)
        or np.ptp(strip) + 1 != len(strip)
        or abs(np.median(offsets[strip])) > 1
    ):
        return None
    return np.median(rims[:, strip], axis=1)
