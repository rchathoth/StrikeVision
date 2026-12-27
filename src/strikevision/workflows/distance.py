"""Estimate distance for the first stable ball observed in a static recording."""

import math
from collections import deque
from collections.abc import Iterable, Iterator
from contextlib import closing
from pathlib import Path
from statistics import median

import numpy as np

from ..calibration.distance import BALL_DIAMETER_M, estimate_distance
from ..calibration.pose import GOAL_HEIGHT_M, GOAL_WIDTH_M
from ..schemas import BallFrame, DistanceEstimate, DistanceReport, StationaryBall
from ..visualization import save_report
from .ball import video_balls
from .calibration import calibrate_video


def _windows(
    frames: Iterable[BallFrame], *, image_size: tuple[int, int] | None = None
) -> Iterator[StationaryBall]:
    """Require a single persistent, unclipped detection over at least 150 ms."""
    window = deque()
    for frame in frames:
        if image_size is not None and (frame.width, frame.height) != image_size:
            raise ValueError("Ball and intrinsics use different image dimensions")
        t = frame.timestamp_s
        if (
            t is None
            or not math.isfinite(t)
            or frame.flags
            or len(frame.candidates) != 1
            or frame.candidates[0].measurement in ("clipped", "elongated")
        ):
            window.clear()
            continue
        if window and (
            frame.frame_index != window[-1].frame_index + 1
            or t <= window[-1].timestamp_s
        ):
            window.clear()
        window.append(frame)
        while len(window) > 5 and t - window[1].timestamp_s >= 0.15:
            window.popleft()
        if len(window) < 5 or t - window[0].timestamp_s < 0.15:
            continue
        balls = [f.candidates[0] for f in window]
        centers = np.array([b.center for b in balls])
        sizes = np.array([b.box_xyxy[2] - b.box_xyxy[0] for b in balls])
        size = np.median(sizes)
        if np.linalg.norm(np.ptp(centers, axis=0)) <= max(2, 0.1 * size) and np.ptp(
            sizes
        ) <= max(3, 0.2 * size):
            fits = [
                b
                for b in balls
                if b.measurement in ("circle", "ellipse") and b.diameter_px
            ]
            diameter = None
            if len(fits) >= max(3, len(balls) // 2 + 1):
                values = np.array([b.diameter_px for b in fits])
                if np.ptp(values) <= max(1.0, 0.05 * np.median(values)):
                    diameter = np.median(values)
                    centers = np.array([b.center for b in fits])
            yield StationaryBall(
                first_frame=window[0].frame_index,
                last_frame=frame.frame_index,
                center=np.median(centers, axis=0),
                diameter_px=diameter,
                circle_count=sum(b.measurement == "circle" for b in fits),
                ellipse_count=sum(b.measurement == "ellipse" for b in fits),
            )


def stationary_ball(
    frames: Iterable[BallFrame], *, image_size: tuple[int, int] | None = None
) -> StationaryBall | None:
    return next(_windows(frames, image_size=image_size), None)


def _rests(windows: Iterable[StationaryBall]) -> Iterator[StationaryBall]:
    """Treat a continuous run of overlapping windows as one observation.

    Slow rolling can pass the short-window test. Reject sustained drift across
    the run rather than using several points along it as independent rests.
    """
    first = best = None
    last_frame = -1
    for ball in windows:
        if ball.first_frame > last_frame:
            if best is not None:
                yield best
            first = best = ball
        elif best is not None:
            limit = max(4, 0.5 * (first.diameter_px or ball.diameter_px or 0))
            if math.dist(first.center, ball.center) > limit:
                best = None
            elif best.diameter_px is None and ball.diameter_px is not None:
                best = ball
        last_frame = ball.last_frame
    if best is not None:
        yield best


def stationary_placements(
    frames: Iterable[BallFrame], *, image_size: tuple[int, int] | None = None
) -> list[StationaryBall]:
    """Do not count overlapping windows or returns to the same spot as new evidence."""
    placements, _ = group_placements(_rests(_windows(frames, image_size=image_size)))
    return placements


def _representative(group: list[StationaryBall]) -> StationaryBall:
    """Pool consistent repeats into one constraint, keeping its original weight."""
    fitted = [ball for ball in group if ball.diameter_px is not None]
    if not fitted:
        return group[0]
    size = median(ball.diameter_px for ball in fitted)
    # Use the stationary-window diameter tolerance. A split vote between two
    # distinct apparent sizes cannot establish a reliable depth constraint.
    supported = [
        ball for ball in fitted if abs(ball.diameter_px - size) <= max(1, 0.05 * size)
    ]
    if len(supported) * 2 <= len(fitted):
        return group[0].model_copy(update={"diameter_px": None})
    if len(supported) == 1:
        return supported[0]
    # Choosing a single window near the median makes even splits depend on
    # arrival order and gives one noisy center control of every fitted flight.
    windows = sorted((ball.first_frame, ball.last_frame) for ball in supported)
    return StationaryBall(
        first_frame=windows[0][0],
        last_frame=max(end for _, end in windows),
        source_windows=windows,
        center=tuple(median(ball.center[i] for ball in supported) for i in (0, 1)),
        diameter_px=median(ball.diameter_px for ball in supported),
        circle_count=sum(ball.circle_count for ball in supported),
        ellipse_count=sum(ball.ellipse_count for ball in supported),
    )


def group_placements(
    balls: Iterable[StationaryBall],
) -> tuple[list[StationaryBall], list[int]]:
    """Map every input to one independent camera constraint in arrival order."""
    groups, indices = [], []
    for ball in balls:
        for i, group in enumerate(groups):
            other = group[0]
            sizes = [v for v in (ball.diameter_px, other.diameter_px) if v]
            if math.dist(ball.center, other.center) < max(
                4, 0.5 * min(sizes, default=0)
            ):
                group.append(ball)
                break
        else:
            i = len(groups)
            groups.append([ball])
        indices.append(i)
    return [_representative(group) for group in groups], indices


def shooting_distance(
    path: Path,
    model: Path,
    *,
    confidence: float = 0.25,
    size: int = 640,
    count: int = 10,
    method: str = "lsd",
    goal_width_m: float = GOAL_WIDTH_M,
    goal_height_m: float = GOAL_HEIGHT_M,
    ball_diameter_m: float = BALL_DIAMETER_M,
    joint: bool = False,
    tile_size: int | None = None,
    debug: Path | None = None,
) -> DistanceReport:
    if not math.isfinite(ball_diameter_m) or ball_diameter_m <= 0:
        raise ValueError("Expected a positive finite ball diameter")
    calibration = calibrate_video(
        path,
        method=method,
        count=count,
        goal_width_m=goal_width_m,
        goal_height_m=goal_height_m,
        debug=debug,
    )
    balls = []
    solution = calibration.solution
    image_size = calibration.image_size
    if solution.pose or (
        joint
        and calibration.goal_status == "candidate"
        and calibration.opening
        and image_size
    ):
        with closing(
            video_balls(path, model, confidence, size=size, tile_size=tile_size)
        ) as frames:
            if joint:
                balls = stationary_placements(frames, image_size=image_size)
            elif first := stationary_ball(frames, image_size=image_size):
                balls = [first]
    ball = balls[0] if balls else None
    shot = estimate_distance(
        ball.center if ball else None,
        calibration.intrinsics,
        solution,
        ball_diameter_m=ball_diameter_m,
    )
    refinement = None
    if joint:
        from ..calibration.joint import joint_calibration

        refinement = joint_calibration(
            calibration, balls, ball_diameter_m=ball_diameter_m
        )
        if refinement.shots:
            shot = refinement.shots[0]
        elif ball and refinement.reason != "no_reliable_diameter":
            shot = DistanceEstimate(status="unavailable", reason="joint_fit_failed")
    report = DistanceReport(
        calibration=calibration,
        ball_diameter_m=ball_diameter_m,
        stationary_ball=ball,
        shot=shot,
        joint=refinement,
    )
    if debug:
        save_report(debug / "distance.json", report)
    return report
