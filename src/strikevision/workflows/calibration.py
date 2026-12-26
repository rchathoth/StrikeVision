"""Combine stationary goal consensus with a metadata-based camera matrix."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..calibration.intrinsics import estimate_intrinsics
from ..calibration.pose import GOAL_HEIGHT_M, GOAL_WIDTH_M, estimate_pose, goal_points
from ..ingestion.camera import read_camera_metadata
from ..ingestion.video import open_video
from ..schemas import CalibrationReport
from ..visualization import save_report
from .goal import inspect_video_goal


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
        first = next(source.decode(stream), None)
        if first is None:
            raise ValueError("No decodable video frames")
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
    # Keep OpenCV out of the PyAV process, as in the detection workflows.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        solution = pool.submit(
            estimate_pose,
            goal.opening,
            intrinsics,
            goal_width_m=goal_width_m,
            goal_height_m=goal_height_m,
        ).result()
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
    report = CalibrationReport(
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
