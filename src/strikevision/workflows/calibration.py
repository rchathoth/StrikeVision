"""Combine stationary goal consensus with metadata or a constrained rectangle."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..calibration.intrinsics import estimate_intrinsics, goal_intrinsics
from ..calibration.pose import GOAL_HEIGHT_M, GOAL_WIDTH_M, estimate_pose, goal_points
from ..ingestion.camera import read_camera_metadata
from ..ingestion.video import decoded_frames, open_video
from ..schemas import CalibrationReport
from ..visualization import save_report
from .goal import inspect_video_goal


def solve_view(
    pool,
    opening,
    intrinsics,
    width,
    height,
    *,
    goal_width_m,
    goal_height_m,
    pixel_aspect_ratio,
    corner_jitter_px,
):
    """Try a constrained rectangle if the metadata cannot supply a valid pose."""

    def solve(k):
        return pool.submit(
            estimate_pose,
            opening,
            k,
            goal_width_m=goal_width_m,
            goal_height_m=goal_height_m,
        ).result()

    solution = solve(intrinsics)
    noise = np.hypot(0.8, corner_jitter_px or 0.0)
    missing = solution.reason in (
        "missing_intrinsics",
        "high_reprojection_error",
        "no_physical_solution",
        "solver_failed",
    )
    inconsistent = solution.pose and solution.pose.reprojection_rmse_px > noise
    if (
        opening
        and (missing or inconsistent)
        and getattr(intrinsics, "reason", None)
        not in ("unsupported_rotation", "invalid_pixel_aspect_ratio")
    ):
        recovered = goal_intrinsics(
            opening,
            width,
            height,
            goal_width_m=goal_width_m,
            goal_height_m=goal_height_m,
            pixel_aspect_ratio=pixel_aspect_ratio,
            corner_jitter_px=corner_jitter_px,
        )
        if recovered is not None:
            alternate = solve(recovered)
            # Four corners. A squared RMS improvement above the noise
            # variance gains over two units of half-squared normalized error.
            if missing and alternate.status != "unavailable":
                return alternate, recovered
            if (
                inconsistent
                and alternate.pose
                and (
                    solution.pose.reprojection_rmse_px**2
                    - alternate.pose.reprojection_rmse_px**2
                    > noise**2
                )
            ):
                return alternate, recovered
    return solution, intrinsics


def calibrate_video(
    path: Path,
    *,
    method: str = "lsd",
    count: int = 10,
    goal_width_m: float = GOAL_WIDTH_M,
    goal_height_m: float = GOAL_HEIGHT_M,
    debug: Path | None = None,
) -> CalibrationReport:
    goal_points(goal_width_m, goal_height_m)  # Validate before decoding.
    with open_video(path, local=True) as (source, stream):
        camera = read_camera_metadata(path, source, stream)
        first = next(decoded_frames(source, stream))
        aspect = float(stream.sample_aspect_ratio or 1)
        if not 0 < aspect < np.inf:
            raise ValueError("Invalid sample aspect ratio")
        if first.rotation % 180:
            aspect = 1 / aspect
        intrinsics = estimate_intrinsics(
            first.width,
            first.height,
            focal_length_35mm_equivalent_mm=camera.focal_length_35mm_equivalent_mm,
            rotation_ccw=first.rotation,
            sample_aspect_ratio=stream.sample_aspect_ratio,
        )

    goal = inspect_video_goal(path, method, count, debug)
    if intrinsics.status == "estimated" and (goal.width, goal.height) != (
        intrinsics.width,
        intrinsics.height,
    ):
        raise ValueError("Goal and intrinsics use different image dimensions")
    jitter = None
    if goal.opening and goal.agreeing_frames:
        agreed = set(goal.agreeing_frames)
        corners = np.array(
            [
                s.detection.opening.polygon()
                for s in goal.samples
                if s.frame_index in agreed
            ]
        )
        jitter = np.sqrt(np.mean((corners - goal.opening.polygon()) ** 2))
    # Keep OpenCV out of the PyAV process, as in the detection workflows.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        solution, intrinsics = solve_view(
            pool,
            goal.opening,
            intrinsics,
            goal.width,
            goal.height,
            goal_width_m=goal_width_m,
            goal_height_m=goal_height_m,
            pixel_aspect_ratio=aspect,
            corner_jitter_px=jitter,
        )
    report = CalibrationReport(
        samples=goal.samples,
        image_width=goal.width,
        image_height=goal.height,
        pixel_aspect_ratio=aspect,
        goal_width_m=goal_width_m,
        goal_height_m=goal_height_m,
        goal_status=goal.status,
        opening=goal.opening,
        intrinsics=intrinsics,
        solution=solution,
        corner_jitter_px=jitter,
    )
    if debug:
        save_report(debug / "calibration.json", report)
    return report
