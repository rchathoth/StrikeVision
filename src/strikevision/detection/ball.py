"""COCO YOLO proposals and independent native-resolution ball measurements."""

from pathlib import Path

import cv2
import numpy as np

from strikevision.schemas import BallCandidate

SIZE = 640
SPORTS_BALL = 32
ANGLES = np.arange(96) * (2 * np.pi / 96)
RAYS = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def _fit_boundary(rgb, center, radius):
    # Sample across the expected contour. Color differences also capture
    # boundaries with similar luminance on the ball and the grass.
    distances = np.arange(0.65 * radius - 1, 1.35 * radius + 1, 0.5)
    coords = center + RAYS[:, None, :] * distances[None, :, None]
    profiles = cv2.remap(
        rgb,
        coords.astype(np.float32),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(float)
    gradient = np.linalg.norm(profiles[:, 4:] - profiles[:, :-4], axis=2)
    prior = np.exp(-0.5 * ((distances[2:-2] - radius) / (0.12 * radius)) ** 2)
    interior = gradient[:, 1:-1]
    local = (interior >= gradient[:, :-2]) & (interior > gradient[:, 2:])
    peaks = 1 + (interior * prior[1:-1] * local).argmax(axis=1)
    points = center + RAYS * distances[peaks + 2, None]
    strong = local.any(axis=1) & (gradient[np.arange(len(peaks)), peaks] >= 65)
    offsets = points - center
    keep = strong
    # Iteratively reject rays that hit internal panels or background clutter.
    tolerance = max(1.0, 0.04 * radius)
    for margin in (2 * tolerance, tolerance, tolerance):
        if keep.sum() < 60:
            return None
        inliers = offsets[keep]
        matrix = np.column_stack((2 * inliers, np.ones(len(inliers))))
        fit = np.linalg.lstsq(matrix, (inliers**2).sum(axis=1), rcond=None)[0]
        shift = fit[:2]
        r = np.sqrt(max(0, fit[2] + shift @ shift))
        residual = np.abs(np.linalg.norm(offsets - shift, axis=1) - r)
        keep = strong & (residual <= margin)
    # Require evidence around the circumference, not just one arc.
    if (
        keep.sum() < 68
        or keep.reshape(8, -1).sum(axis=1).min() < 4
        or np.linalg.norm(shift) > 0.25 * radius
        or abs(r - radius) > 0.2 * radius
    ):
        return None
    return center + shift, 2 * r


def measure_ball(rgb, box, confidence):
    x1, y1, x2, y2 = box
    h, w = rgb.shape[:2]
    width, height = x2 - x1, y2 - y1
    center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    diameter = None
    if min(x1, y1, w - x2, h - y2) <= 1:
        reason = "clipped"
    elif min(width, height) < 12:
        reason = "too_small"
    elif max(width, height) > 1.25 * min(width, height):
        reason = "elongated"
    else:
        fit = _fit_boundary(rgb, center, (width + height) / 4)
        reason = "weak_boundary"
        if fit is not None:
            center, diameter = fit
            reason = "circle"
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
