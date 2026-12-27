"""Offline session analysis from a video or aligned detector evidence."""

import math
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from ..calibration.distance import BALL_DIAMETER_M, estimate_distance
from ..calibration.joint import joint_calibration
from ..calibration.pose import GOAL_HEIGHT_M, GOAL_WIDTH_M
from ..foot import PoseFrame, infer_foot, is_retrieval, read_poses, video_poses
from ..metrics import measure_flight
from ..schemas import (
    CalibrationReport,
    DistanceEstimate,
    JointCalibration,
    PoseEstimate,
    ShotEvent,
    ShotMetrics,
    ShotReport,
)
from ..session import SessionSummary, summarize
from ..trajectory import Trajectory, reconstruct
from ..visualization import save_report
from .calibration import calibrate_video
from .distance import group_placements
from .local_calibration import local_calibrations
from .shots import _read_track, segment_recording, validate_time_scale
from .tracking import track_video


class AnalyzedShot(ShotMetrics):
    first_motion_frame: int
    last_observed_frame: int
    review_end_frame: int
    contact_s: float
    contact_interval_s: tuple[float, float]
    effective_fps: float | None
    measured_count: int | None = None
    distance_std_m: float | None = None
    pixel_sensitivity_m: float | None = None
    segment_end: str
    trajectory: Trajectory | None = None
    local_calibration: CalibrationReport | None = None
    local_joint: JointCalibration | None = None


class AnalysisReport(BaseModel):
    schema_version: Literal["1.0", "1.1"] = "1.1"
    timing_status: (
        Literal[
            "assumed_normal_speed", "supplied_capture_scale", "unknown_capture_rate"
        ]
        | None
    ) = None
    capture_time_scale: float | None = None
    frame_issues: dict[str, int] = Field(default_factory=dict)
    frame_count: int
    ball_diameter_m: float
    calibration: CalibrationReport | None
    joint: JointCalibration | None
    shots: list[AnalyzedShot]
    summary: SessionSummary
    retrieval_ids: list[int]
    warnings: list[str] = Field(default_factory=list)


def _refine(calibration, events, diameter):
    setups = {
        event.shot_id: event.setup
        for event in events
        if event.setup and all(map(math.isfinite, event.setup.center))
    }
    placements, positions = group_placements(setups.values())
    indices = dict(zip(setups, positions, strict=True))
    try:
        fit = joint_calibration(calibration, placements, ball_diameter_m=diameter)
    except (np.linalg.LinAlgError, ArithmeticError):
        fit = JointCalibration(
            status="unavailable", reason="ill_conditioned", observations=placements
        )
    return fit, indices


def _frame_rate(event: ShotEvent, flight: Trajectory | None = None):
    if not (
        event.last_rest_s
        <= event.contact_s
        <= event.first_motion_s
        <= event.last_observed_s
    ):
        return None
    last_s, last_frame = event.last_observed_s, event.last_observed_frame
    if flight and flight.samples:
        # A VFR tail after the crossing or loss of the supported fit cannot
        # qualify a low-cadence launch for advanced measurements.
        end = next(
            (s for s in flight.samples if s.position_m[2] >= 0), flight.samples[-1]
        )
        for row in event.observations:
            if (
                row.timestamp_s is not None
                and row.timestamp_s >= end.timestamp_s - 1e-9
            ):
                last_s, last_frame = row.timestamp_s, row.frame_index
                break
    elapsed = last_s - event.last_rest_s
    span = last_frame - event.last_rest_frame
    if not math.isfinite(elapsed) or elapsed <= 0 or span <= 0:
        return None
    fps = span / elapsed
    return fps if math.isfinite(fps) else None


def _measure(event: ShotEvent, calibration, fit, index, poses, diameter, slow_motion):
    fps = _frame_rate(event)
    result = AnalyzedShot(
        shot_id=event.shot_id,
        contact_s=event.contact_s,
        contact_interval_s=(event.last_rest_s, event.first_motion_s),
        first_motion_frame=event.first_motion_frame,
        last_observed_frame=event.last_observed_frame,
        review_end_frame=event.review_end_frame,
        segment_end=event.end_reason,
        measured_count=sum(
            r.point.source in ("full", "crop") and r.point.observation is not None
            for r in event.observations
        ),
        effective_fps=None if slow_motion else fps,
    )
    if fps is None:
        result.reasons["timing"] = "invalid_timestamps"
        return result
    if slow_motion or fps < 30 - 1e-6:
        result.reasons["timing"] = (
            "unknown_capture_rate" if slow_motion else "below_30_fps"
        )
        return result
    foot = infer_foot(event, poses)
    result.foot = foot.foot
    if foot.reason:
        result.reasons["foot"] = foot.reason
    result.reasons["spin"] = "not_independently_validated"
    if calibration is None:
        result.reasons["calibration"] = "missing_calibration"
        return result
    if calibration.goal_status != "candidate":
        result.reasons["calibration"] = calibration.goal_status
        return result
    radial = 0.0
    if fit and index is not None and fit.status == "estimated":
        distance = fit.shots[index]
        radial = fit.radial_k1 or 0.0
        calibration = calibration.model_copy(
            update={
                "intrinsics": fit.intrinsics,
                "solution": PoseEstimate(status="estimated", pose=fit.pose),
            }
        )
    elif fit and fit.reason not in (
        "missing_calibration",
        "no_reliable_diameter",
        "no_stationary_ball",
    ):
        distance = DistanceEstimate(status="unavailable", reason="joint_fit_failed")
    else:
        distance = estimate_distance(
            event.origin_px,
            calibration.intrinsics,
            calibration.solution,
            ball_diameter_m=diameter,
        )
    if distance.status != "estimated":
        result.reasons["distance_m"] = distance.reason
        result.reasons["trajectory"] = "missing_metric_origin"
        return result
    result.origin_m, result.distance_m = distance.origin_m, distance.distance_m
    result.distance_std_m = distance.distance_std_m
    result.pixel_sensitivity_m = distance.pixel_sensitivity_m
    try:
        flight = reconstruct(
            event,
            calibration,
            distance.origin_m,
            ball_diameter_m=diameter,
            radial_k1=radial,
            origin_std_m=distance.distance_std_m
            or (
                0
                if calibration.intrinsics.method == "goal_geometry"
                else distance.pixel_sensitivity_m or 0
            ),
            joint=fit if fit and fit.status == "estimated" else None,
        )
    except (np.linalg.LinAlgError, ArithmeticError):
        result.reasons["trajectory"] = "ill_conditioned"
        return result
    if flight.status == "estimated":
        fps = result.effective_fps = _frame_rate(event, flight)
        if fps is None or fps < 30 - 1e-6:
            result.origin_m = result.distance_m = None
            result.distance_std_m = result.pixel_sensitivity_m = None
            result.foot = "unknown"
            result.reasons = {"timing": "below_30_fps" if fps else "invalid_timestamps"}
            return result
        result.contact_s = flight.samples[0].timestamp_s
    result.trajectory = flight
    measure_flight(
        result,
        flight,
        fps=fps,
        goal_width_m=calibration.goal_width_m,
        goal_height_m=calibration.goal_height_m,
        ball_diameter_m=diameter,
    )
    return result


def analyze_shots(
    report: ShotReport,
    calibration: CalibrationReport | None = None,
    *,
    poses: list[PoseFrame] | None = None,
    local_views: dict[int, CalibrationReport] | None = None,
    ball_diameter_m: float = BALL_DIAMETER_M,
    slow_motion: bool = False,
    joint: bool = True,
    goal_width_m: float = GOAL_WIDTH_M,
    goal_height_m: float = GOAL_HEIGHT_M,
) -> AnalysisReport:
    """Analyze segmented observations without decoding or loading model weights."""
    if not math.isfinite(ball_diameter_m) or ball_diameter_m <= 0:
        raise ValueError("Expected a positive finite ball diameter")
    validate_time_scale(report.capture_time_scale, slow_motion=slow_motion)
    warnings = []
    if report.frame_issues.get("geometry_change"):
        warnings.append("Image geometry changed. Shared camera calibration disabled.")
        if calibration:
            goal_width_m, goal_height_m = (
                calibration.goal_width_m,
                calibration.goal_height_m,
            )
        calibration = None
    poses = poses or []
    local_views = local_views or {}
    retrievals = {
        event.shot_id
        for event in report.shots
        if poses
        and not slow_motion
        and _frame_rate(event) is not None
        and is_retrieval(event, poses)
    }
    events = [s for s in report.shots if s.shot_id not in retrievals]
    fit, indices = None, {}
    if calibration:
        goal_width_m, goal_height_m = (
            calibration.goal_width_m,
            calibration.goal_height_m,
        )
        if calibration.image_size and any(
            (r.width, r.height) != calibration.image_size
            for shot in report.shots
            for r in shot.observations
        ):
            raise ValueError("Track and calibration use different image dimensions")
        shared = [
            e
            for e in events
            if e.shot_id not in local_views and (_frame_rate(e) or 0) >= 30 - 1e-6
        ]
        if (
            joint
            and shared
            and not slow_motion
            and calibration.goal_status == "candidate"
        ):
            fit, indices = _refine(calibration, shared, ball_diameter_m)
    shots = []
    for event in events:
        local = local_views.get(event.shot_id)
        refinement, index = fit, indices.get(event.shot_id)
        if local:
            if (local.goal_width_m, local.goal_height_m) != (
                goal_width_m,
                goal_height_m,
            ):
                raise ValueError("Local calibration uses different goal dimensions")
            if local.image_size and any(
                (r.width, r.height) != local.image_size for r in event.observations
            ):
                raise ValueError(
                    "Track and local calibration use different image dimensions"
                )
            refinement, index = None, None
            if joint and not slow_motion and (_frame_rate(event) or 0) >= 30 - 1e-6:
                refinement, mapping = _refine(local, [event], ball_diameter_m)
                index = mapping.get(event.shot_id)
        shot = _measure(
            event,
            local or calibration,
            refinement,
            index,
            poses,
            ball_diameter_m,
            slow_motion,
        )
        if local:
            shot.local_calibration, shot.local_joint = local, refinement
        shots.append(shot)
    if slow_motion:
        warnings.append(
            "Original capture rate unknown. Contact times use playback seconds and shot detection may be incomplete."
        )
    if report.frame_issues:
        warnings.append(
            "Frame issues detected. Check frame_issues for counts and affected timing."
        )
    if not report.shots:
        warnings.append("No stationary launches confirmed.")
    if fit and fit.rejected_observations:
        warnings.append("Inconsistent placements excluded from joint calibration.")
    return AnalysisReport(
        timing_status="unknown_capture_rate"
        if slow_motion
        else (
            "supplied_capture_scale"
            if report.capture_time_scale is not None
            else "assumed_normal_speed"
        ),
        capture_time_scale=report.capture_time_scale,
        frame_issues=report.frame_issues,
        warnings=warnings,
        frame_count=report.frame_count,
        retrieval_ids=sorted(retrievals),
        ball_diameter_m=ball_diameter_m,
        calibration=calibration,
        joint=fit,
        shots=shots,
        summary=summarize(
            shots, goal_width_m=goal_width_m, goal_height_m=goal_height_m
        ),
    )


def analyze_source(
    source: Path,
    model: Path,
    *,
    size=960,
    tile_size: int | None = None,
    calibration: Path | None = None,
    poses: Path | None = None,
    pose_model: Path | None = None,
    joint=True,
    slow_motion=False,
    capture_time_scale: float | None = None,
    debug: Path | None = None,
    goal_width_m=GOAL_WIDTH_M,
    goal_height_m=GOAL_HEIGHT_M,
    ball_diameter_m=BALL_DIAMETER_M,
) -> AnalysisReport:
    factor = validate_time_scale(capture_time_scale, slow_motion=slow_motion)
    clock = {"capture_time_scale": factor} if factor != 1 else {}
    video = None if source.suffix.lower() == ".jsonl" else source
    if pose_model and (not video or poses):
        raise ValueError("Use --pose-model with video only, without --poses")
    if not all(
        math.isfinite(v) and v > 0
        for v in (ball_diameter_m, goal_width_m, goal_height_m)
    ):
        raise ValueError("Ball and goal dimensions must be positive and finite")
    if debug:
        debug.mkdir(parents=True)
    warnings = []
    camera = None
    if calibration:
        camera = CalibrationReport.model_validate_json(calibration.read_bytes())
    elif video:
        try:
            camera = calibrate_video(
                video,
                goal_width_m=goal_width_m,
                goal_height_m=goal_height_m,
                debug=debug / "camera" if debug else None,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            warnings.append(f"Automatic calibration unavailable: {exc}")
    if video:
        options = dict(clock)
        if tile_size is not None:
            options["tile_size"] = tile_size
        rows = track_video(video, model, size, **options)
    else:
        rows = _read_track(source)
    if debug and video:
        with (debug / "track.jsonl").open("w") as out:

            def save_tracks():
                for row in rows:
                    out.write(row.model_dump_json() + "\n")
                    yield row

            events = segment_recording(save_tracks(), capture_time_scale)
    else:
        events = segment_recording(rows, capture_time_scale)
    landmarks = []
    if poses and not slow_motion:
        try:
            landmarks = read_poses(poses)
        except (OSError, ValueError) as exc:
            warnings.append(f"Pose file unavailable: {exc}")
    if pose_model and not slow_motion:
        try:
            landmarks = video_poses(video, pose_model, events.shots, **clock)
        except (OSError, ValueError, RuntimeError) as exc:
            warnings.append(f"Pose inference unavailable: {exc}")
        if debug:
            (debug / "poses.jsonl").write_text(
                "".join(p.model_dump_json() + "\n" for p in landmarks)
            )
    if factor != 1:
        landmarks = [
            p.model_copy(update={"timestamp_s": p.timestamp_s * factor})
            for p in landmarks
        ]
    views = {}
    fixed = not events.frame_issues.get("geometry_change")
    if video and camera and not slow_motion and fixed:
        try:
            views = local_calibrations(video, camera, events.shots)
        except (OSError, ValueError, RuntimeError) as exc:
            warnings.append(f"Local calibration unavailable: {exc}")
    analysis = analyze_shots(
        events,
        camera,
        poses=landmarks,
        local_views=views,
        joint=joint,
        slow_motion=slow_motion,
        ball_diameter_m=ball_diameter_m,
        goal_width_m=goal_width_m,
        goal_height_m=goal_height_m,
    )
    analysis.warnings.extend(warnings)
    if debug:
        from ..review import save_review

        save_report(debug / "shots.json", events)
        save_report(debug / "analysis.json", analysis)
        accepted = [e for e in events.shots if e.shot_id not in analysis.retrieval_ids]
        save_review(
            video if fixed else None,
            debug,
            accepted,
            analysis.shots,
            analysis.calibration,
        )
    return analysis
