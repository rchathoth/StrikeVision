"""Experimental goal frame proposals in upright image pixels."""

from collections import Counter
from dataclasses import dataclass
from itertools import product
from operator import itemgetter

import cv2
import numpy as np

from strikevision.detection.edges import EdgeMap, supported_lines
from strikevision.detection.refine import (
    intersection,
    localize,
    obstructed_foot,
    painted_line,
    refine,
    tube_appearance,
    unit,
)
from strikevision.schemas import GoalReport, Method, Opening


@dataclass
class Segment:
    points: np.ndarray
    detector: Method
    scale: float


def segments(gray, method):
    result = []
    half = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    for scale, image in [(1.0, gray), (0.5, half)]:
        groups = {}
        if method != Method.hough:
            lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV)
            groups[Method.lsd] = lsd.detect(image)[0]
        if method != Method.lsd:
            height = gray.shape[0] * scale
            groups[Method.hough] = cv2.HoughLinesP(
                cv2.Canny(image, 50, 150),
                1,
                np.pi / 180,
                threshold=15,
                minLineLength=max(10, height * 0.06),
                maxLineGap=max(3, height * 0.015),
            )
        for name, lines in groups.items():
            if lines is not None:
                points = (lines.reshape(-1, 2, 2).astype(float) + 0.5) / scale - 0.5
                result.extend(Segment(p, name, scale) for p in points)
    return result


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def supports(bar, posts, edges):
    """Find posts near both ends of the bar in a single pass."""
    start, end = bar
    axis = end - start
    span = np.linalg.norm(axis)
    matches = [[], []]
    fragments = [[], []]
    for top, base in posts:
        direction = base - top
        length = np.linalg.norm(direction)
        denom = cross(axis, direction)
        if abs(denom) < 0.45 * span * length:
            continue
        u = cross(top - start, direction) / denom
        side = 0 if u < 0.5 else 1
        offset = abs(u - side)
        if offset > 0.25:
            continue
        corner = start + u * axis
        error = np.linalg.norm(corner - top) / length
        if error > 2 or corner[1] >= base[1]:
            continue
        if error <= 0.58:
            matches[side].append((error + offset, corner, base))
        elif corner[1] < top[1]:
            fragments[side].append((error + offset, corner, base, top))
    # Only bridge missing upper sections with independent gradient support.
    for candidates, partial in zip(matches, fragments):
        if not candidates:
            candidates.extend(
                (cost, corner, base)
                for cost, corner, base, top in partial
                if edges.coverage(corner, top) >= 0.75
            )
        yield sorted(candidates, key=itemgetter(0))[:8]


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
        and (left / a) @ (right / b) > 0.90
    )


def _proposals(bars, posts, edges, diagnostics):
    h, w = edges.gx.shape
    proposals = []
    cache = {}
    if diagnostics is not None:
        reasons = Counter()
        attempts = []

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
        if attempt is not None:
            attempt["boundaries"] = [s.details() for s in boundaries]
        support = min(s.support for s in boundaries)
        if support < 0.80:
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
        tl = intersection(bar.line, left.line)
        tr = intersection(bar.line, right.line)
        bl, br = left.line[1], right.line[1]
        if obstructed_foot(edges, left, -1) or obstructed_foot(edges, right, 1):
            stripe = painted_line(edges, left, right)
            if stripe is None:
                return "obstructed_base"
            bl, br = stripe
        quad = np.float32([tl, tr, br, bl])
        area = cv2.contourArea(quad)
        if (quad < 2).any() or (quad >= [w - 2, h - 2]).any():
            return "outside"
        if not cv2.isContourConvex(quad) or area < 0.012 * w * h or not plausible(quad):
            return "refined_geometry"
        pairs = sum(s.thickness is not None for s in boundaries)
        chroma, deviations = zip(
            *(tube_appearance(edges, b, i) for b, i in zip(boundaries, [1, -1, 1]))
        )
        if np.linalg.norm(np.ptp(chroma, axis=0)) > 65:
            return "inconsistent_paint"
        # Net supports often diverge much more than the front posts.
        divergence = abs(cross(unit(quad[3] - quad[0]), unit(quad[2] - quad[1])))
        quality = (0.8 * support + 0.2 * pairs / 3) * (1 - divergence)
        # A textured line on a wall or pitch often lacks a second tube edge.
        # Discount such outlines before the area/centrality comparison.
        if pairs < 2:
            quality *= 1 - min(0.25, np.median(deviations) / 60)
        if attempt is not None:
            attempt.update(quad=quad.tolist(), quality=float(quality))
        # Do not let a lone low-quality outline win simply because it is largest.
        if quality < 0.60:
            return "low_quality"
        proposals.append((quality, error, area, quad, attempt))
        return "accepted"

    for bar in bars:
        left, right = supports(bar, posts, edges)
        if diagnostics is not None and (not left or not right):
            reasons["no_post_pair"] += 1
        for (le, tl, bl), (re, tr, br) in product(left, right):
            attempt = {} if diagnostics is not None else None
            reason = evaluate(tl, tr, br, bl, le + re, attempt)
            if attempt is not None:
                reasons[reason] += 1
                attempt.update(
                    initial=np.array([tl, tr, br, bl]).tolist(), decision=reason
                )
                attempts.append(attempt)
    if diagnostics is not None:
        diagnostics.update(counts=dict(reasons), attempts=attempts)
    return proposals


def _rank(proposals, edges):
    h, w = edges.gx.shape
    # Prefer continuous paired edges over a tighter but truncated outline.
    unique = []
    for quality, error, area, quad, attempt in sorted(
        proposals, key=lambda p: p[0] - 0.04 * p[1], reverse=True
    ):
        if any(
            np.linalg.norm(quad - ref, axis=1).max() < 0.10 * np.sqrt(other)
            for _, other, ref, _ in unique
        ):
            if attempt is not None:
                attempt["decision"] = "duplicate"
            continue
        unique.append((quality, area, quad, attempt))
    report = GoalReport(
        width=w, height=h, status="not_found", candidate_count=len(unique)
    )
    if not unique:
        return report
    largest = max(area for _, area, _, _ in unique)
    ranked = []
    diagonal = np.hypot(w, h)
    for quality, area, quad, attempt in unique:
        center = np.linalg.norm(quad.mean(axis=0) - [w / 2, h / 2])
        centrality = 1 - 2 * center / diagonal
        score = quality * (0.6 * area / largest + 0.4 * centrality)
        if attempt is not None:
            attempt["score"] = float(score)
        ranked.append((score, quad, attempt))
    ranked.sort(key=itemgetter(0), reverse=True)
    best, quad, attempt = ranked[0]
    if len(ranked) > 1 and best - ranked[1][0] < 0.05:
        report.status = "ambiguous"
    else:
        report.status = "candidate"
        measured = localize(edges, quad)
        if (
            np.all(measured >= 2)
            and np.all(measured < [w - 2, h - 2])
            and cv2.isContourConvex(np.float32(measured))
            and plausible(measured)
        ):
            quad = measured
        report.opening = Opening.from_polygon(quad)
        if attempt is not None:
            attempt["quad"] = quad.tolist()
            attempt["decision"] = "selected"
    return report


def detect_goal(
    rgb: np.ndarray, method: Method = Method.lsd, *, diagnostics: dict | None = None
) -> tuple[GoalReport, list[Segment]]:
    h, w = rgb.shape[:2]
    if min(h, w) < 32:
        raise ValueError("Image must be at least 32 pixels on each side")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    report, raw = _detect_channel(gray, rgb, method, diagnostics)
    if report.status == "not_found":
        # Red paint on grass may have almost no luminance contrast. Retry
        # with red excess only when enough saturated paint is present.
        red = cv2.subtract(rgb[:, :, 0], rgb[:, :, 1])
        if np.count_nonzero(red >= 65) > 0.001 * w * h:
            trace = {} if diagnostics is not None else None
            alternate, segments_found = _detect_channel(red, rgb, method, trace)
            if alternate.status != "not_found":
                if diagnostics is not None:
                    diagnostics.update(trace, channel="red_excess")
                return alternate, segments_found
    return report, raw


def _detect_channel(gray, rgb, method, diagnostics):
    h, w = gray.shape
    raw = segments(gray, method)
    edges = EdgeMap(gray, rgb)
    bars, posts = [], []
    groups = [raw]
    if method == Method.both:
        groups.append([s for s in raw if s.detector == Method.lsd])
    for group in groups:
        points = np.asarray([s.points for s in group])
        for p in supported_lines(points, edges):
            dx, dy = np.abs(p[1] - p[0])
            if dx > dy and dx > w * 0.12:
                bars.append(p[p[:, 0].argsort()])
            elif dy > dx and dy > h * 0.07:
                posts.append(p[p[:, 1].argsort()])

    if diagnostics is not None:
        diagnostics.update(
            raw=len(raw),
            bars=np.asarray(bars).tolist(),
            posts=np.asarray(posts).tolist(),
        )
    proposals = _proposals(bars, posts, edges, diagnostics)
    return _rank(proposals, edges), raw
