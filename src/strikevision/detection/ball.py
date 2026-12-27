"""COCO YOLO proposals and independent native-resolution ball measurements."""

from pathlib import Path

import cv2
import numpy as np

from strikevision.schemas import BallCandidate

SIZE = 640
SPORTS_BALL = 32
ANGLES = np.arange(96) * (2 * np.pi / 96)
RAYS = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def _profiles(rgb, center, distances):
    coords = center + RAYS[:, None] * distances[None, :, None]
    return cv2.remap(
        rgb,
        coords.astype(np.float32),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(float)


def _chroma_ellipse(rgb, center, radius):
    """Locate the silhouette when the pitch has a distinct, consistent hue."""
    distances = np.arange(0.15 * radius, 1.65 * radius, 0.25)
    profiles = _profiles(rgb, center, distances)
    # Project color onto the difference between ball and background, removing
    # brightness first. A dark panel and a white panel have similar chroma.
    chroma = profiles - profiles.mean(axis=2, keepdims=True)
    inside, outside = distances < 0.5 * radius, distances > 1.45 * radius
    ball = np.median(chroma[:, inside], axis=(0, 1))
    axis = np.median(chroma[:, outside], axis=(0, 1)) - ball
    if np.linalg.norm(axis) < 30:
        return None
    fraction = (chroma - ball) @ axis / (axis @ axis)
    inner = np.median(fraction[:, inside], axis=1)
    outer = np.median(fraction[:, outside], axis=1)
    supported = (inner < 0.25) & (outer > 0.75)
    if supported.sum() < 68:
        return None

    def crossing(level):
        above = fraction >= np.asarray(level).reshape(-1, 1)
        j = np.maximum(1, above.argmax(axis=1))
        rows = np.arange(len(RAYS))
        lo, hi = fraction[rows, j - 1], fraction[rows, j]
        step = np.clip((level - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
        return distances[j - 1] + 0.25 * step

    # A cast shadow reduces the color amplitude just outside the contour.
    # Estimate its attenuation from local versus distant background luma.
    luma = profiles @ [0.299, 0.587, 0.114]
    j = np.rint((crossing(0.5) + 1 - distances[0]) / 0.25).astype(int)
    indices = np.clip(j[:, None] + np.arange(-2, 3), 0, len(distances) - 1)
    near = np.median(np.take_along_axis(luma, indices, axis=1), axis=1)
    far = np.median(luma[:, outside], axis=1)
    attenuation = np.clip(near / np.maximum(far, 1), 0.45, 1)
    edge = crossing((inner + attenuation) / 2)
    supported &= (edge > 0.5 * radius) & (edge < 1.45 * radius)
    supported &= crossing(0.75) - crossing(0.25) < 3.5
    points = RAYS * edge[:, None]
    # Clip outliers by distance to the fitted ellipse. A sphere projects
    # to an ellipse off axis, and the solver consumes the equal-area diameter.
    keep = supported
    for margin in (2, 1.3, 1, 1):
        if keep.sum() < 60:
            return None
        try:
            shift, axes, angle = cv2.fitEllipseDirect(points[keep].astype(np.float32))
        except cv2.error:
            return None
        if min(axes) <= 0 or not np.isfinite([*shift, *axes, angle]).all():
            return None
        rotation = cv2.getRotationMatrix2D((0, 0), angle, 1)[:, :2]
        normalized = (points - shift) @ rotation.T * 2 / axes
        residual = abs(np.linalg.norm(normalized, axis=1) - 1) * np.mean(axes) / 2
        keep = supported & (residual <= margin * max(1, 0.04 * radius))
    diameter = np.sqrt(np.prod(axes))
    if (
        not _distributed(keep)
        or max(axes) > 1.25 * min(axes)
        or np.linalg.norm(shift) > 0.25 * radius
        or abs(diameter / 2 - radius) > 0.2 * radius
    ):
        return None
    return center + shift, diameter


def _distributed(keep):
    """Require support around the circumference, not just one arc."""
    sectors = keep.reshape(8, -1).sum(axis=1)
    return (
        keep.sum() >= 68
        and sectors.min() >= 2
        and (sectors + np.roll(sectors, 1)).min() >= 8
    )


def _fit_boundary(rgb, center, radius):
    # Sample across the expected contour. Color differences also capture
    # boundaries with similar luminance on the ball and the grass.
    distances = np.arange(0.5 * radius - 1, 1.45 * radius + 1, 0.5)
    profiles = _profiles(rgb, center, distances)
    gradient = np.linalg.norm(profiles[:, 4:] - profiles[:, :-4], axis=2)
    prior = np.exp(-0.5 * ((distances[2:-2] - radius) / (0.21 * radius)) ** 2)
    interior = gradient[:, 1:-1]
    local = (interior >= gradient[:, :-2]) & (interior > gradient[:, 2:])
    # A panel can have more contrast than the silhouette. Prefer transitions
    # into the local background sampled farther out on the same ray.
    exterior = np.median(profiles[:, -4:], axis=1, keepdims=True)
    difference = np.linalg.norm(profiles[:, 5:-1] - exterior, axis=2)
    score = interior * prior[1:-1] / (1 + difference / 220)

    def edge_points(weights):
        peaks = 1 + weights.argmax(axis=1)
        rows = np.arange(len(peaks))
        a, b, c = (gradient[rows, peaks + i] for i in (-1, 0, 1))
        # Parabolic interpolation on the half-pixel grid.
        offset = 0.25 * (c - a) / np.maximum(2 * b - a - c, 1)
        return RAYS * (distances[peaks + 2] + offset)[:, None], local.any(axis=1) & (
            b >= 65
        )

    offsets, strong = edge_points(score * local)
    # Seed from well-separated triplets so a shadow on one arc cannot
    # pull the entire initial circle down. Score at most one edge per ray.
    tolerance = max(1.0, 0.04 * radius)
    triples = (np.arange(96)[:, None] + [0, 26, 61]) % 96
    pts = offsets[triples[strong[triples].all(axis=1)]]
    if not len(pts):
        return None
    design = np.concatenate((2 * pts, np.ones((*pts.shape[:2], 1))), axis=2)
    fit = np.linalg.solve(design, (pts**2).sum(axis=2, keepdims=True))[:, :, 0]
    shifts = fit[:, :2]
    sizes = np.sqrt(np.maximum(0, fit[:, 2] + (shifts**2).sum(axis=1)))
    # Compare hypotheses against *all* strong peaks, so an internal panel
    # selected in the first pass does not suppress a true outer edge.
    rows, cols = np.nonzero(local & (interior >= 65))
    points = RAYS[rows] * distances[cols + 3, None]
    errors = np.linalg.norm(points - shifts[:, None], axis=2) - sizes[:, None]
    votes = np.maximum(0, 1 - (errors / (1.5 * tolerance)) ** 2)
    _, starts = np.unique(rows, return_index=True)
    support = np.maximum.reduceat(votes, starts, axis=1)
    best = support.sum(axis=1).argmax()
    shift, r = shifts[best], sizes[best]
    # Revisit all local peaks near the initial fit, including weaker
    # transitions between a dark panel and the shadow below the ball.
    along = RAYS @ shift
    expected = along + np.sqrt(np.maximum(0, r**2 - shift @ shift + along**2))
    proximity = np.abs(distances[3:-3] - expected[:, None])
    weights = np.minimum(interior, 150) * local / (1 + (proximity / tolerance) ** 2)
    offsets, strong = edge_points(weights)
    for margin in (1.5 * tolerance, tolerance, tolerance):
        delta = offsets - shift
        radii = np.linalg.norm(delta, axis=1)
        keep = strong & (np.abs(radii - r) <= margin) & (radii > 0)
        if keep.sum() < 60:
            return None
        jac = np.column_stack((delta[keep] / radii[keep, None], np.ones(keep.sum())))
        correction = np.linalg.lstsq(jac, radii[keep] - r, rcond=None)[0]
        shift += correction[:2]
        r += correction[2]
    if (
        not _distributed(keep)
        or np.linalg.norm(shift) > 0.25 * radius
        or abs(r - radius) > 0.2 * radius
    ):
        return None
    return center + shift, 2 * r


def _rim_check(rgb, center, diameter):
    """Check the relative sharpness of the fitted boundary in native pixels."""
    radius = diameter / 2
    # A broad transition can still have a strong peak on a high-contrast
    # silhouette. Compare its central slope to contrast over a wider band.
    profile = _profiles(rgb, center, radius + np.array([-2, -1, 1, 2, 3]))
    near = np.linalg.norm(profile[:, 2] - profile[:, 1], axis=1)
    full = np.linalg.norm(profile[:, 3] - profile[:, 0], axis=1)
    # A foreground object can replace a whole arc of a small ball. Require
    # a consistent exterior around the rim before trusting such a short arc.
    outer = profile[:, 4]
    sectors = np.median(outer.reshape(8, -1, 3), axis=1)
    background = np.median(outer, axis=0)
    # A cast shadow or a lighter stripe of grass changes brightness while
    # largely preserving the hue of a chromatic pitch.
    if np.ptp(background) > 28:
        scales = (sectors @ background) / (background @ background)
        sectors /= np.clip(scales, 0.45, 1.55)[:, None]
    change = np.linalg.norm(sectors - background, axis=1)
    if max(change) > max(28, 4 * np.median(change)):
        return False, False
    sharp = (near >= 65) & (near > 0.7 * full)
    if diameter < 12:
        complete = _distributed(sharp)
        return complete, complete
    return True, np.median(near / np.maximum(full, 1)) > 0.65


def measure_ball(rgb, box, confidence):
    x1, y1, x2, y2 = box
    h, w = rgb.shape[:2]
    width, height = x2 - x1, y2 - y1
    center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    diameter = None
    if min(x1, y1, w - x2, h - y2) <= 1:
        reason = "clipped"
    elif min(width, height) < 8:
        reason = "too_small"
    elif max(width, height) > 1.25 * min(width, height):
        reason = "elongated"
    else:
        radius = (width + height) / 4
        fit = _chroma_ellipse(rgb, center, radius)
        reason = "ellipse"
        if fit is None:
            fit = _fit_boundary(rgb, center, radius)
            reason = "circle"
        if fit is None:
            reason = "too_small" if min(width, height) < 12 else "weak_boundary"
        else:
            fitted, size = fit
            if size < 8:
                reason = "too_small"
            elif size < 24:
                use_center, use_size = _rim_check(rgb, fitted, size)
                if use_center:
                    center = fitted
                if use_size:
                    diameter = size
                else:
                    reason = "weak_boundary"
            else:
                center, diameter = fit
    return BallCandidate(
        box_xyxy=box,
        confidence=confidence,
        center=tuple(center),
        diameter_px=diameter,
        measurement=reason,
    )


class BallDetector:
    def __init__(self, model: Path, confidence: float = 0.25, *, size: int = SIZE):
        if not model.is_file():
            raise ValueError(f"Missing YOLO ONNX model: {model}")
        if not 0 < confidence < 1:
            raise ValueError("Confidence must be between zero and one")
        if size <= 0 or size % 32:
            raise ValueError("YOLO input size must be a positive multiple of 32")
        self.size = size
        self.confidence = confidence
        try:
            self.net = cv2.dnn.readNetFromONNX(str(model))
        except cv2.error as exc:
            raise ValueError(f"Cannot load ONNX model: {exc}") from exc

    def detect(
        self, rgb: np.ndarray, *, threshold: float | None = None
    ) -> list[BallCandidate]:
        h, w = rgb.shape[:2]
        threshold = self.confidence if threshold is None else threshold
        size = self.size
        scale = size / max(w, h)
        rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
        left, top = (size - rw) // 2, (size - rh) // 2
        padded = np.full((size, size, 3), 114, np.uint8)
        padded[top : top + rh, left : left + rw] = cv2.resize(rgb, (rw, rh))
        try:
            self.net.setInput(cv2.dnn.blobFromImage(padded, 1 / 255))
            output = self.net.forward()
        except cv2.error as exc:
            raise ValueError(f"YOLO inference failed: {exc}") from exc
        if output.ndim != 3 or output.shape[:2] != (1, 84):
            raise ValueError("Expected raw COCO YOLO output [1, 84, N]")
        rows = output[0].T
        scores = rows[:, 4 + SPORTS_BALL]
        boxes, confidences = [], []
        for row in rows[scores > threshold]:
            if row[4:].argmax() != SPORTS_BALL or not np.isfinite(row).all():
                continue
            x, y, bw, bh = map(float, row[:4])
            x1 = max(0, (x - bw / 2 - left) * w / rw)
            y1 = max(0, (y - bh / 2 - top) * h / rh)
            x2 = min(w, (x + bw / 2 - left) * w / rw)
            y2 = min(h, (y + bh / 2 - top) * h / rh)
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2 - x1, y2 - y1])
                confidences.append(float(row[4 + SPORTS_BALL]))
        candidates = []
        for i in cv2.dnn.NMSBoxes(boxes, confidences, threshold, 0.45):
            x, y, bw, bh = boxes[i]
            candidates.append(measure_ball(rgb, (x, y, x + bw, y + bh), confidences[i]))
        return candidates
