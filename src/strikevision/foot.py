"""Distinguish kicking and hand retrieval from upright landmarks near ball contact."""

from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing
from dataclasses import dataclass
from math import dist, isfinite
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from .schemas import Point, ShotEvent

_APPROACH_S = 0.12
_MAX_SWING_GAP_S = 0.06
_MIN_VISIBILITY = 0.65
_TIME_TOLERANCE_S = 0.001
_RETRIEVAL_WINDOW_S = 0.22
_MIN_HAND_CONTACT_S = 0.12
_MAX_HAND_GAP_S = 0.07


class PoseLandmark(BaseModel):
    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)
    visibility: float = Field(ge=0, le=1)


class PoseFrame(BaseModel):
    """One timed source frame, with anatomical landmarks in upright pixels."""

    frame_index: int = Field(ge=0)
    timestamp_s: float = Field(allow_inf_nan=False)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    left_ankle: PoseLandmark | None = None
    left_toe: PoseLandmark | None = None
    right_ankle: PoseLandmark | None = None
    right_toe: PoseLandmark | None = None
    left_wrist: PoseLandmark | None = None
    right_wrist: PoseLandmark | None = None


@dataclass(frozen=True)
class FootEstimate:
    foot: Literal["left", "right", "unknown"]
    reason: str | None = None


def read_poses(path: Path) -> list[PoseFrame]:
    """Read a JSONL file containing source-aligned pose observations."""
    with path.open("rb") as stream:
        poses = []
        for number, line in enumerate(stream, 1):
            try:
                poses.append(PoseFrame.model_validate_json(line))
            except ValidationError as exc:
                raise ValueError(f"{path}, line {number}: {exc}") from exc
    return poses


def _contact_bounds(shot: ShotEvent) -> tuple[float, float]:
    # Contact is bracketed by the last rest and first motion measurements.
    return min(shot.last_rest_s, shot.contact_s - 0.04), max(
        shot.first_motion_s, shot.contact_s + 0.04
    )


@dataclass(frozen=True)
class _Foot:
    ankle: Point
    toe: Point

    def distance_to(self, point: Point) -> float:
        dx, dy = self.toe[0] - self.ankle[0], self.toe[1] - self.ankle[1]
        span_sq = dx * dx + dy * dy
        if not span_sq:
            return dist(self.ankle, point)
        offset_x, offset_y = point[0] - self.ankle[0], point[1] - self.ankle[1]
        fraction = (offset_x * dx + offset_y * dy) / span_sq
        fraction = min(1.0, max(0.0, fraction))
        return dist(
            (self.ankle[0] + fraction * dx, self.ankle[1] + fraction * dy), point
        )


def _visible_point(
    landmark: PoseLandmark | None, width: int, height: int
) -> Point | None:
    if (
        landmark is not None
        and landmark.visibility >= _MIN_VISIBILITY
        and 0 <= landmark.x < width
        and 0 <= landmark.y < height
    ):
        return landmark.x, landmark.y
    return None


def _visible_foot(
    ankle: PoseLandmark | None, toe: PoseLandmark | None, width: int, height: int
) -> _Foot | None:
    ankle_px = _visible_point(ankle, width, height)
    toe_px = _visible_point(toe, width, height)
    if ankle_px is not None and toe_px is not None and dist(ankle_px, toe_px) >= 1:
        return _Foot(ankle_px, toe_px)
    return None


def _swing_strength(
    samples: list[tuple[float, _Foot]],
    origin: Point,
    bounds: tuple[float, float],
    scale: float,
    reach: float,
) -> float:
    if len(samples) < 3:
        return 0.0
    distances = [foot.distance_to(origin) for _, foot in samples]
    near = [
        i
        for i, (time, _) in enumerate(samples)
        if bounds[0] <= time <= bounds[1] + _MAX_SWING_GAP_S
        and distances[i] <= 1.5 * reach
    ]
    strength = 0.0
    for i in near:
        time, foot = samples[i]
        if time > bounds[1] or distances[i] > reach:
            continue
        if not any(0.0 < abs(time - samples[j][0]) <= _MAX_SWING_GAP_S for j in near):
            continue
        for j in range(i - 1, -1, -1):
            earlier, previous = samples[j]
            elapsed = time - earlier
            if elapsed > _APPROACH_S or samples[j + 1][0] - earlier > _MAX_SWING_GAP_S:
                break
            if elapsed < 0.025:
                continue
            closing_distance = distances[j] - distances[i]
            movement = (
                dist(foot.ankle, previous.ankle) + dist(foot.toe, previous.toe)
            ) / 2
            if closing_distance < max(0.35 * scale, 5.0 * scale * elapsed):
                continue
            if movement < max(0.5 * scale, 7.0 * scale * elapsed):
                continue
            strength = max(strength, closing_distance / (elapsed * scale))
    return strength


def _aligned_poses(
    shot: ShotEvent, poses: list[PoseFrame], start: float, end: float
) -> tuple[list[PoseFrame], str | None]:
    if not shot.observations:
        return [], "missing_ball_geometry"
    relevant = sorted(
        (pose for pose in poses if start <= pose.timestamp_s <= end),
        key=lambda pose: pose.frame_index,
    )
    if not relevant:
        return [], "missing_pose"
    first = shot.observations[0]
    size = first.width, first.height
    known_times = {row.frame_index: row.timestamp_s for row in shot.observations}
    known_times[shot.last_rest_frame] = shot.last_rest_s
    known_times[shot.first_motion_frame] = shot.first_motion_s
    previous_index, previous_time = -1, float("-inf")
    for pose in relevant:
        if (pose.width, pose.height) != size:
            return [], "pose_geometry_mismatch"
        index, time = pose.frame_index, pose.timestamp_s
        expected = known_times.get(index)
        if (
            index <= previous_index
            or time <= previous_time
            or (expected is not None and abs(time - expected) > _TIME_TOLERANCE_S)
            or (
                index < shot.last_rest_frame
                and time > shot.last_rest_s + _TIME_TOLERANCE_S
            )
            or (
                index > shot.first_motion_frame
                and time < shot.first_motion_s - _TIME_TOLERANCE_S
            )
        ):
            return [], "pose_timing_mismatch"
        previous_index, previous_time = index, time
    return relevant, None


def _foot_samples(poses: list[PoseFrame], *, paired: bool):
    feet = []
    for pose in poses:
        lfoot = _visible_foot(pose.left_ankle, pose.left_toe, pose.width, pose.height)
        rfoot = _visible_foot(pose.right_ankle, pose.right_toe, pose.width, pose.height)
        feet.append((lfoot, rfoot))

    spans = []
    for side in zip(*feet, strict=True):
        lengths = [dist(foot.ankle, foot.toe) for foot in side if foot is not None]
        spans.append(median(lengths) if lengths else 0.0)
    if not spans:
        return [], []

    def checked(foot, reference):
        if (
            foot is not None
            and 0.5 * reference <= dist(foot.ankle, foot.toe) <= 2 * reference
        ):
            return foot
        return None

    left, right = [], []
    for pose, (lfoot, rfoot) in zip(poses, feet, strict=True):
        lfoot, rfoot = checked(lfoot, spans[0]), checked(rfoot, spans[1])
        if paired and (lfoot is None or rfoot is None):
            continue
        if lfoot is not None:
            left.append((pose.timestamp_s, lfoot))
        if rfoot is not None:
            right.append((pose.timestamp_s, rfoot))
    return left, right


def _foot_strengths(shot: ShotEvent, left, right):
    if not left and not right:
        return 0.0, 0.0
    foot_span = median(dist(foot.ankle, foot.toe) for _, foot in left + right)
    diameter = shot.setup.diameter_px if shot.setup else None
    if diameter is None or not isfinite(diameter):
        diameter = 0.0
    scale = max(5.0, diameter, foot_span)
    reach = max(5.0, 0.85 * diameter, 0.55 * foot_span)
    start, _ = _contact_bounds(shot)
    bounds = start, shot.first_motion_s + _TIME_TOLERANCE_S
    return (
        _swing_strength(left, shot.origin_px, bounds, scale, reach),
        _swing_strength(right, shot.origin_px, bounds, scale, reach),
    )


def infer_foot(shot: ShotEvent, poses: list[PoseFrame]) -> FootEstimate:
    """Require a timed approach to the ball and enough visibility to compare feet."""
    start, end = _contact_bounds(shot)
    relevant, issue = _aligned_poses(shot, poses, start - _APPROACH_S, end)
    if issue:
        return FootEstimate("unknown", issue)
    left, right = _foot_samples(relevant, paired=True)
    if len(left) < 3:
        return FootEstimate("unknown", "insufficient_visible_pose")
    left_strength, right_strength = _foot_strengths(shot, left, right)
    if not left_strength and not right_strength:
        return FootEstimate("unknown", "no_corroborated_foot_contact")
    if min(left_strength, right_strength) * 1.5 >= max(left_strength, right_strength):
        return FootEstimate("unknown", "ambiguous_foot_contact")
    return FootEstimate("left" if left_strength > right_strength else "right")


def _carries_ball(
    shot: ShotEvent,
    poses: dict[int, PoseFrame],
    wrist_name: Literal["left_wrist", "right_wrist"],
    diameter: float,
) -> bool:
    setup = poses[shot.last_rest_frame]
    start = _visible_point(getattr(setup, wrist_name), setup.width, setup.height)
    origin = shot.origin_px
    reach = max(4.0, 1.15 * diameter)
    if start is None or dist(start, origin) > reach:
        return False

    previous_time = shot.last_rest_s
    offset = start[0] - origin[0], start[1] - origin[1]
    for count, row in enumerate(shot.observations, 1):
        time, ball = row.timestamp_s, row.point.observation
        pose = poses.get(row.frame_index)
        if (
            time is None
            or not 0 < time - previous_time <= _MAX_HAND_GAP_S + 1e-9
            or time > shot.contact_s + _RETRIEVAL_WINDOW_S
            or row.flags
            or row.track_id != shot.track_id
            or row.point.source not in ("full", "crop")
            or ball is None
            or row.point.center != ball.center
            or ball.measurement == "clipped"
            or pose is None
        ):
            return False
        wrist = _visible_point(getattr(pose, wrist_name), pose.width, pose.height)
        if wrist is None or dist(wrist, ball.center) > reach:
            return False
        motion_offset = wrist[0] - ball.center[0], wrist[1] - ball.center[1]
        if dist(motion_offset, offset) > max(4.0, 0.65 * diameter):
            return False
        if (
            count >= 3
            and time - shot.contact_s >= _MIN_HAND_CONTACT_S - 1e-9
            and dist(ball.center, origin) >= max(12.0, 2 * diameter)
            and dist(wrist, start) >= max(10.0, 1.5 * diameter)
        ):
            return True
        previous_time = time
    return False


def is_retrieval(shot: ShotEvent, poses: list[PoseFrame]) -> bool:
    """Identify a hand moving with the measured ball from its stationary setup."""
    relevant, issue = _aligned_poses(
        shot,
        poses,
        shot.last_rest_s - _TIME_TOLERANCE_S,
        shot.contact_s + _RETRIEVAL_WINDOW_S,
    )
    if issue:
        return False
    aligned = {pose.frame_index: pose for pose in relevant}
    if shot.last_rest_frame not in aligned:
        return False
    diameter = shot.setup.diameter_px if shot.setup else None
    if diameter is None:
        ball = shot.observations[0].point.observation
        if ball is None:
            return False
        left, top, right, bottom = ball.box_xyxy
        diameter = ball.diameter_px or min(right - left, bottom - top)
    if not isfinite(diameter) or diameter <= 0:
        return False
    if not (
        _carries_ball(shot, aligned, "left_wrist", diameter)
        or _carries_ball(shot, aligned, "right_wrist", diameter)
    ):
        return False
    start, end = _contact_bounds(shot)
    contact_poses, issue = _aligned_poses(shot, poses, start - _APPROACH_S, end)
    if issue:
        return False
    # A single visible swing can contradict the pickup even when the other
    # foot is occluded and anatomical attribution is unavailable.
    return not any(_foot_strengths(shot, *_foot_samples(contact_poses, paired=False)))


_landmarker = None
_mediapipe = None


def _load_landmarker(model: Path) -> None:
    global _landmarker, _mediapipe
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise ValueError("MediaPipe is required for video pose estimation") from exc
    vision = mp.tasks.vision
    # Stateless detection avoids carrying a tracked person across gaps between shots.
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=2,
    )
    try:
        _landmarker = vision.PoseLandmarker.create_from_options(options)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"Could not open MediaPipe pose model {model}: {exc}") from exc
    _mediapipe = mp


def _detect_frame(rgb: np.ndarray, index: int, timestamp: float) -> PoseFrame:
    height, width = rgb.shape[:2]
    image = _mediapipe.Image(image_format=_mediapipe.ImageFormat.SRGB, data=rgb)
    landmarks = _landmarker.detect(image).pose_landmarks
    pose = PoseFrame(
        frame_index=index, timestamp_s=timestamp, width=width, height=height
    )
    if len(landmarks) != 1:
        return pose

    for name, landmark_index in (
        ("left_wrist", 15),
        ("right_wrist", 16),
        ("left_ankle", 27),
        ("right_ankle", 28),
        ("left_toe", 31),
        ("right_toe", 32),
    ):
        if landmark_index >= len(landmarks[0]):
            continue
        landmark = landmarks[0][landmark_index]
        if (
            landmark.visibility is not None
            and 0 <= landmark.visibility <= 1
            and isfinite(landmark.x)
            and isfinite(landmark.y)
        ):
            setattr(
                pose,
                name,
                PoseLandmark(
                    x=landmark.x * width,
                    y=landmark.y * height,
                    visibility=landmark.visibility,
                ),
            )
    return pose


def video_poses(
    path: Path, model: Path, shots: list[ShotEvent], *, capture_time_scale: float = 1.0
) -> list[PoseFrame]:
    """Run pose detection in capture-time contact windows and retain source PTS."""
    if not isfinite(capture_time_scale) or capture_time_scale <= 0:
        raise ValueError("Capture time scale must be positive and finite")
    if not shots:
        return []
    if not model.is_file():
        raise ValueError(f"Expected a local MediaPipe pose model: {model}")

    from .ingestion.video import read_frames

    windows = []
    for shot in shots:
        start, end = _contact_bounds(shot)
        windows.append(
            (start - _APPROACH_S, max(end, shot.contact_s + _RETRIEVAL_WINDOW_S))
        )
    windows.sort()
    merged: list[tuple[float, float]] = []
    for start, end in windows:
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(merged[-1][1], end)
        else:
            merged.append((start, end))

    poses = []
    try:
        with (
            closing(read_frames(path, fixed=False)) as frames,
            ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool,
        ):
            pool.submit(_load_landmarker, model).result()
            remaining = iter(merged)
            window = next(remaining)
            for frame in frames:
                if frame.flags or frame.timestamp is None:
                    continue
                timestamp = float(frame.timestamp)
                capture_time = timestamp * capture_time_scale
                while window is not None and capture_time > window[1]:
                    window = next(remaining, None)
                if window is None:
                    break
                if capture_time >= window[0]:
                    rgb = np.ascontiguousarray(frame.upright())
                    poses.append(
                        pool.submit(_detect_frame, rgb, frame.index, timestamp).result()
                    )
    except BrokenProcessPool as exc:
        raise ValueError("MediaPipe pose worker terminated unexpectedly") from exc
    return poses
