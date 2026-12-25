"""Local background subtraction for short gaps in a confirmed ball track."""

import cv2
import numpy as np


class Background:
    """Keep one grayscale reference, refreshed only by detector observations."""

    def __init__(self):
        self.reference = None

    def update(self, rgb, track_id, point):
        if track_id is None:
            self.reference = None
            return point
        if point.observation is not None:
            x1, y1, x2, y2 = point.observation.box_xyxy
            self.span = max(x2 - x1, y2 - y1)
            self.origin = np.array(point.center)
            self.track_id = track_id
            self.reference = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        elif (
            point.source == "predicted"
            and self.reference is not None
            and self.track_id == track_id
            and self.span >= 12
        ):
            center = self._locate(rgb, np.array(point.center))
            if center is not None:
                return point.model_copy(
                    update={
                        "source": "foreground",
                        "center": center,
                        "forward_center": point.center,
                    }
                )
        return point

    def _locate(self, rgb, expected):
        span = self.span
        # Slow motion leaves overlapping silhouettes and an unreliable centroid.
        if np.linalg.norm(expected - self.origin) < 0.85 * span:
            return None
        h, w = self.reference.shape
        side = min(h, w, max(192, round(7 * span)))
        x, y = np.clip(np.rint(expected - side / 2), 0, [w - side, h - side]).astype(
            int
        )
        old = self.reference[y : y + side, x : x + side]
        new = cv2.cvtColor(rgb[y : y + side, x : x + side], cv2.COLOR_RGB2GRAY)
        # Compensate small translations. A heavily changing view is unsafe.
        window = cv2.createHanningWindow((side, side), cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(
            old.astype(np.float32), new.astype(np.float32), window
        )
        if response < 0.2 or np.hypot(dx, dy) > 0.08 * side:
            if np.median(cv2.absdiff(old, new)) > 4:
                return None
            dx = dy = 0
        aligned = cv2.warpAffine(
            old,
            np.float32([[1, 0, dx], [0, 1, dy]]),
            (side, side),
            borderMode=cv2.BORDER_REPLICATE,
        )
        if np.mean(cv2.absdiff(aligned, new) > 40) > 0.25:
            return None
        # Subtract in both directions, excluding the ball's old location.
        delta = cv2.GaussianBlur(
            new.astype(np.float32) - aligned, (0, 0), max(1, span * 0.025)
        )
        candidates = []
        for sign in (1, -1):
            mask = (sign * delta > 50).astype(np.uint8)
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (max(3, round(span * 0.08) | 1),) * 2
            )
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
            for (left, top, bw, bh, area), center in zip(
                stats[1:], centers[1:], strict=True
            ):
                if min(left, top, side - left - bw, side - top - bh) <= 1:
                    continue
                if (
                    not 0.22 * span**2 <= area <= 1.65 * span**2
                    or max(bw, bh) > 2 * span
                ):
                    continue
                if min(bw, bh) < 0.32 * span or area < 0.4 * bw * bh:
                    continue
                center += [x, y]
                if np.linalg.norm(center - self.origin - [dx, dy]) < 0.6 * span:
                    continue
                if np.linalg.norm(center - expected) < 0.9 * span:
                    candidates.append(tuple(center))
        # Abstain on ambiguity. Never feed the centroid back into the Kalman filter.
        return candidates[0] if len(candidates) == 1 else None
