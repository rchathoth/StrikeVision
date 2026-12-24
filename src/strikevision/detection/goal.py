"""Experimental goal frame proposals in upright image pixels."""

from dataclasses import dataclass
from enum import StrEnum

import cv2
import numpy as np

from strikevision.schemas.goal import GoalReport, Opening


class Method(StrEnum):
    lsd = "lsd"
    hough = "hough"
    both = "both"


@dataclass
class Segment:
    points: np.ndarray
    detector: Method
    scale: float


def segments(gray, method):
    h = gray.shape[0]
    result = []
    for scale in (1.0, 0.5):
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        groups = []
        if method != Method.hough:
            groups.append(
                (
                    Method.lsd,
                    cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV).detect(small)[0],
                )
            )
        if method != Method.lsd:
            edges = cv2.Canny(small, 50, 150)
            groups.append(
                (
                    Method.hough,
                    cv2.HoughLinesP(
                        edges,
                        1,
                        np.pi / 180,
                        threshold=15,
                        minLineLength=max(10, h * scale * 0.06),
                        maxLineGap=max(3, h * scale * 0.015),
                    ),
                )
            )
        for name, lines in groups:
            if lines is None:
                continue
            for line in lines.reshape(-1, 2, 2):
                points = (line.astype(float) + 0.5) / scale - 0.5
                result.append(Segment(points, name, scale))
    return result


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def supports(bar, posts, side):
    """Intersect the bar with posts starting near this end."""
    start, end = bar
    axis = end - start
    span = np.linalg.norm(axis)
    matches = []
    for top, base in posts:
        direction = base - top
        denom = cross(axis, direction)
        if abs(denom) < 0.45 * span * np.linalg.norm(direction):
            continue
        u = cross(top - start, direction) / denom
        if abs(u - side) > 0.09:
            continue
        corner = start + u * axis
        error = np.linalg.norm(corner - top) / np.linalg.norm(direction)
        if error > 0.16:
            continue
        matches.append((error + abs(u - side), corner, base))
    return sorted(matches, key=lambda m: m[0])[:8]


def detect_goal(
    rgb: np.ndarray, method: Method = Method.lsd
) -> tuple[GoalReport, list[Segment]]:
    h, w = rgb.shape[:2]
    if min(h, w) < 32:
        raise ValueError("Image must be at least 32 pixels on each side")
    raw = segments(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), method)
    bars, posts = [], []
    for segment in raw:
        p = segment.points
        dx, dy = np.abs(p[1] - p[0])
        if dx > dy and dx > w * 0.12:
            bars.append(p[p[:, 0].argsort()])
        elif dy > dx and dy > h * 0.07:
            posts.append(p[p[:, 1].argsort()])
    proposals = []
    for bar in bars:
        left = supports(bar, posts, 0)
        if not left:
            continue
        right = supports(bar, posts, 1)
        for le, tl, bl in left:
            for re, tr, br in right:
                quad = np.float32([tl, tr, br, bl])
                if (
                    not cv2.isContourConvex(quad)
                    or (quad < 0).any()
                    or (quad >= [w, h]).any()
                ):
                    continue
                area = cv2.contourArea(quad)
                if area < 0.012 * w * h:
                    continue
                proposals.append((le + re, area, quad))
    # Group near-identical outlines, favoring the inner opening within each group.
    unique = []
    for error, area, quad in sorted(proposals, key=lambda p: p[0]):
        for i, (_, other, ref) in enumerate(unique):
            if np.linalg.norm(quad - ref, axis=1).max() < 0.09 * np.sqrt(other):
                if area < other and error < 0.22:
                    unique[i] = (error, area, quad)
                break
        else:
            unique.append((error, area, quad))
    report = GoalReport(
        width=w, height=h, status="not_found", candidate_count=len(unique)
    )
    if not unique:
        return report, raw
    largest = max(a for _, a, _ in unique)

    def score(item):
        _, area, quad = item
        center = np.linalg.norm(quad.mean(axis=0) - [w / 2, h / 2])
        return 0.6 * area / largest + 0.4 * (1 - 2 * center / np.hypot(w, h))

    unique.sort(key=score, reverse=True)
    if len(unique) > 1 and score(unique[0]) - score(unique[1]) < 0.05:
        report.status = "ambiguous"
    else:
        tl, tr, br, bl = unique[0][2]
        report.status = "candidate"
        report.opening = Opening(
            top_left=tl, top_right=tr, bottom_right=br, bottom_left=bl
        )
    return report, raw
