"""Offline session analysis from a video or aligned detector evidence."""

import math
from pathlib import Path
from typing import Literal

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
from ..segmentation import segment_shots
from ..session import SessionSummary, summarize
from ..trajectory import Trajectory, reconstruct
from ..visualization import save_report
from .calibration import calibrate_video
from .local_calibration import local_calibrations
from .shots import _read_track
from .tracking import track_video


class AnalyzedShot(ShotMetrics):
    first_motion_frame: int
    last_observed_frame: int
    review_end_frame: int
    contact_s: float
    contact_interval_s: tuple[float, float]
    effective_fps: float | None
    segment_end: str
    trajectory: Trajectory | None = None
    local_calibration: CalibrationReport | None = None
    local_joint: JointCalibration | None = None


class AnalysisReport(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    frame_count: int
    ball_diameter_m: float
    calibration: CalibrationReport | None
    joint: JointCalibration | None
    shots: list[AnalyzedShot]
    summary: SessionSummary
    retrieval_ids: list[int]
    warnings: list[str] = Field(default_factory=list)


def _refine(calibration, events, diameter):
    # Repeated attempts from one spot are separate shots, but must not
    # artificially narrow the camera uncertainty through duplicate constraints.
    placements, indices = [], {}
    for event in events:
        setup = event.setup
        if setup is None:
            continue
        for i, other in enumerate(placements):
            if math.dist(setup.center, other.center) < max(
                4, 0.5 * (setup.diameter_px or other.diameter_px or 0)
            ):
                if setup.diameter_px and not other.diameter_px:
                    placements[i] = setup
                break
        else:
            i = len(placements)
            placements.append(setup)
        indices[event.shot_id] = i
    fit = joint_calibration(calibration, placements, ball_diameter_m=diameter)
    return fit, indices


def _measure(event: ShotEvent, calibration, fit, index, poses, diameter, slow_motion):
    elapsed = event.last_observed_s - event.last_rest_s
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid shot timestamps")
    fps = (event.last_observed_frame - event.last_rest_frame) / elapsed
    result = AnalyzedShot(
        shot_id=event.shot_id,
        contact_s=event.contact_s,
        contact_interval_s=(event.last_rest_s, event.first_motion_s),
        first_motion_frame=event.first_motion_frame,
        last_observed_frame=event.last_observed_frame,
        review_end_frame=event.review_end_frame,
        segment_end=event.end_reason,
        effective_fps=None if slow_motion else fps,
    )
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
    flight = reconstruct(
        event,
        calibration,
        distance.origin_m,
        ball_diameter_m=diameter,
        radial_k1=radial,
        origin_std_m=distance.distance_std_m or distance.pixel_sensitivity_m or 0,
    )
    result.trajectory = flight
    if flight.status == "estimated":
        result.contact_s = flight.samples[0].timestamp_s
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
    poses = poses or []
    local_views = local_views or {}
    retrievals = {
        event.shot_id
        for event in report.shots
        if poses and not slow_motion and is_retrieval(event, poses)
    }
    events = [s for s in report.shots if s.shot_id not in retrievals]
    fit, indices = None, {}
    if calibration:
        goal_width_m, goal_height_m = (
            calibration.goal_width_m,
            calibration.goal_height_m,
        )
        intrinsics = calibration.intrinsics
        if intrinsics.matrix and any(
            (r.width, r.height) != (intrinsics.width, intrinsics.height)
            for shot in report.shots
            for r in shot.observations
        ):
            raise ValueError("Track and calibration use different image dimensions")
        shared = [e for e in events if e.shot_id not in local_views]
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
            if local.intrinsics.matrix and any(
                (r.width, r.height) != (local.intrinsics.width, local.intrinsics.height)
                for r in event.observations
            ):
                raise ValueError(
                    "Track and local calibration use different image dimensions"
                )
            refinement, index = None, None
            if joint and not slow_motion:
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
    return AnalysisReport(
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
    calibration: Path | None = None,
    poses: Path | None = None,
    pose_model: Path | None = None,
    joint=True,
    slow_motion=False,
    debug: Path | None = None,
    goal_width_m=GOAL_WIDTH_M,
    goal_height_m=GOAL_HEIGHT_M,
    ball_diameter_m=BALL_DIAMETER_M,
) -> AnalysisReport:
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
    camera = None
    if calibration:
        camera = CalibrationReport.model_validate_json(calibration.read_bytes())
    elif video:
        camera = calibrate_video(
            video,
            goal_width_m=goal_width_m,
            goal_height_m=goal_height_m,
            debug=debug / "camera" if debug else None,
        )
    rows = track_video(video, model, size) if video else _read_track(source)
    if debug and video:
        with (debug / "track.jsonl").open("w") as out:

            def save_tracks():
                for row in rows:
                    out.write(row.model_dump_json() + "\n")
                    yield row

            events = segment_shots(save_tracks())
    else:
        events = segment_shots(rows)
    landmarks = read_poses(poses) if poses else []
    warnings = []
    if pose_model and not slow_motion:
        try:
            landmarks = video_poses(video, pose_model, events.shots)
        except (OSError, ValueError, RuntimeError) as exc:
            warnings.append(f"Pose inference unavailable: {exc}")
        if debug:
            (debug / "poses.jsonl").write_text(
                "".join(p.model_dump_json() + "\n" for p in landmarks)
            )
    views = (
        local_calibrations(video, camera, events.shots)
        if video and camera and not slow_motion
        else {}
    )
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
        save_review(video, debug, accepted, analysis.shots, camera)
    return analysis
