"""Experimental goal frame proposals in upright image pixels."""

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum

import cv2
import numpy as np

from strikevision.detection.edges import EdgeMap, supported_lines
from strikevision.detection.refine import intersection, refine, unit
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


def supports(bar, posts, side, edges):
    """Intersect the bar with posts starting near this end."""
    start, end = bar
    axis = end - start
    span = np.linalg.norm(axis)
    matches = []
    fragments = []
    for top, base in posts:
        direction = base - top
        denom = cross(axis, direction)
        if abs(denom) < 0.45 * span * np.linalg.norm(direction):
            continue
        u = cross(top - start, direction) / denom
        if abs(u - side) > 0.25:
            continue
        corner = start + u * axis
        error = np.linalg.norm(corner - top) / np.linalg.norm(direction)
        if error > 2 or corner[1] >= base[1]:
            continue
        if error > 0.58:
            if corner[1] < top[1]:
                fragments.append((error + abs(u - side), corner, base, top))
        else:
            matches.append((error + abs(u - side), corner, base))
    # Only extrapolate a short lower fragment when the missing part has
    # independent gradient support all the way toward the crossbar.
    if not matches:
        matches = [
            (error, corner, base)
            for error, corner, base, top in fragments
            if edges.coverage(corner, top) >= 0.75
        ]
    return sorted(matches, key=lambda m: m[0])[:8]


def plausible(quad):
    """Broad perspective limits. Projected post heights need not agree."""
    tl, tr, br, bl = quad
    left, right = bl - tl, br - tr
    a, b = np.linalg.norm(left), np.linalg.norm(right)
    width = np.linalg.norm(tr - tl)
    return (
        min(a, b) > 0
        and max(a, b) < 2.8 * min(a, b)
        and 0.85 < 2 * width / (a + b) < 4.4
        and unit(left) @ unit(right) > 0.90
    )


def detect_goal(
    rgb: np.ndarray, method: Method = Method.lsd, *, diagnostics: dict | None = None
) -> tuple[GoalReport, list[Segment]]:
    h, w = rgb.shape[:2]
    if min(h, w) < 32:
        raise ValueError("Image must be at least 32 pixels on each side")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    raw = segments(gray, method)
    edges = EdgeMap(gray, rgb)
    bars, posts = [], []
    groups = [raw]
    if method == Method.both:
        groups.append([s for s in raw if s.detector == Method.lsd])
    for p in (
        line
        for group in groups
        for line in supported_lines(np.asarray([s.points for s in group]), edges)
    ):
        dx, dy = np.abs(p[1] - p[0])
        if dx > dy and dx > w * 0.12:
            bars.append(p[p[:, 0].argsort()])
        elif dy > dx and dy > h * 0.07:
            posts.append(p[p[:, 1].argsort()])
    reasons = Counter()
    attempts = []
    proposals = []
    cache = {}

    def boundary(a, b, inward, height, post):
        key = (*a, *b, inward, round(0.075 * height), post)
        if key not in cache:
            cache[key] = refine(edges, np.array([a, b]), inward, height, post=post)
        return cache[key]

    def evaluate(tl, tr, br, bl, error, attempt):
        quad = np.float32([tl, tr, br, bl])
        if not cv2.isContourConvex(quad) or cv2.contourArea(quad) < 0.008 * w * h:
            return "small_or_nonconvex"
        if not plausible(quad):
            return "initial_geometry"
        a, b = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
        bar = boundary(tl, tr, 1, (a + b) / 2, False)
        left = boundary(tl, bl, -1, a, True)
        right = boundary(tr, br, 1, b, True)
        boundaries = [bar, left, right]
        if diagnostics is not None:
            attempt["boundaries"] = [s.details() for s in boundaries]
        if min(s.support for s in boundaries) < 0.80:
            return "weak_support"
        bar_direction = unit(bar.line[1] - bar.line[0])
        for post in (left, right):
            top, base = post.line
            if (base < 2).any() or (base >= [w - 2, h - 2]).any():
                return "clipped_base"
            if edges.coverage(0.15 * top + 0.85 * base, base) < 0.55:
                return "unsupported_base"
            if abs(cross(bar_direction, unit(base - top))) < 0.4:
                return "parallel"
        quad = np.float32(
            [
                intersection(bar.line, left.line),
                intersection(bar.line, right.line),
                right.line[1],
                left.line[1],
            ]
        )
        area = cv2.contourArea(quad)
        if (quad < 2).any() or (quad >= [w - 2, h - 2]).any():
            return "outside"
        if not cv2.isContourConvex(quad) or area < 0.012 * w * h or not plausible(quad):
            return "refined_geometry"
        support = min(s.support for s in boundaries)
        pairs = sum(s.thickness is not None for s in boundaries)
        # Net supports often diverge much more than the front posts.
        divergence = abs(cross(unit(quad[3] - quad[0]), unit(quad[2] - quad[1])))
        quality = (0.8 * support + 0.2 * pairs / 3) * (1 - divergence)
        if diagnostics is not None:
            attempt.update(quad=quad.tolist(), quality=float(quality))
        # Do not let a lone low-quality outline win simply because it is largest.
        if quality < 0.60:
            return "low_quality"
        proposals.append((quality, error, area, quad, attempt))
        return "accepted"

    for bar in bars:
        left = supports(bar, posts, 0, edges)
        right = supports(bar, posts, 1, edges)
        if not left or not right:
            reasons["no_post_pair"] += 1
        for le, tl, bl in left:
            for re, tr, br in right:
                attempt = {}
                reason = evaluate(tl, tr, br, bl, le + re, attempt)
                reasons[reason] += 1
                if diagnostics is not None:
                    attempt.update(
                        initial=np.array([tl, tr, br, bl]).tolist(), decision=reason
                    )
                    attempts.append(attempt)
    # Prefer continuous paired edges over a tighter but truncated outline.
    unique = []
    for quality, error, area, quad, attempt in sorted(
        proposals, key=lambda p: p[0] - 0.04 * p[1], reverse=True
    ):
        if any(
            np.linalg.norm(quad - ref, axis=1).max() < 0.10 * np.sqrt(other)
            for _, other, ref, _ in unique
        ):
            attempt["decision"] = "duplicate"
            continue
        unique.append((quality, area, quad, attempt))
    if diagnostics is not None:
        diagnostics.update(
            raw=len(raw),
            bars=np.asarray(bars).tolist(),
            posts=np.asarray(posts).tolist(),
            counts=dict(reasons),
            attempts=attempts,
        )
    report = GoalReport(
        width=w, height=h, status="not_found", candidate_count=len(unique)
    )
    if not unique:
        return report, raw
    largest = max(a for _, a, _, _ in unique)

    def score(item):
        quality, area, quad, _ = item
        center = np.linalg.norm(quad.mean(axis=0) - [w / 2, h / 2])
        return quality * (
            0.6 * area / largest + 0.4 * (1 - 2 * center / np.hypot(w, h))
        )

    unique.sort(key=score, reverse=True)
    for item in unique:
        item[-1]["score"] = float(score(item))
    if len(unique) > 1 and score(unique[0]) - score(unique[1]) < 0.05:
        report.status = "ambiguous"
    else:
        tl, tr, br, bl = unique[0][2]
        report.status = "candidate"
        report.opening = Opening(
            top_left=tl, top_right=tr, bottom_right=br, bottom_left=bl
        )
        unique[0][-1]["decision"] = "selected"
    return report, raw
