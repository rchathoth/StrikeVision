"""Recover shots wholly within stable views of an otherwise unstable recording."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..calibration.pose import estimate_pose
from ..detection.consensus import consensus
from ..ingestion.video import _frame, fixed_geometry, open_video
from ..schemas import CalibrationReport, GoalSample, ShotEvent
from . import detect_frames
from .goal import _detect


def _indices(event):
    # Include both sides of contact even when a long motion tail would make
    # uniform sampling miss the stationary setup.
    start = event.setup.first_frame if event.setup else event.last_rest_frame
    rest = np.linspace(start, event.last_rest_frame, 3)
    motion = np.linspace(event.first_motion_frame, event.last_observed_frame, 7)
    return sorted({round(float(i)) for i in np.r_[rest, motion]})


def _selected_frames(path, indices):
    remaining = indices.copy()
    with open_video(path, local=True) as (source, stream):
        for index, raw in enumerate(fixed_geometry(source.decode(stream))):
            if index in remaining:
                remaining.remove(index)
                yield _frame(index, raw)
    if remaining:
        raise ValueError("Recording changed between tracking and local calibration")


def local_calibrations(
    path: Path, base: CalibrationReport, events: list[ShotEvent]
) -> dict[int, CalibrationReport]:
    """Recheck each unstable session's shots in one additional decode pass.

    Return only locally supported openings. Preserve pose ambiguity so any
    disambiguation still requires the normal independent calibration evidence.
    """
    intrinsics = base.intrinsics
    if base.goal_status != "unstable" or not events or intrinsics.matrix is None:
        return {}

    windows = {event.shot_id: _indices(event) for event in events}
    frames = _selected_frames(path, set().union(*windows.values()))
    samples = {}
    for frame, rgb, report in detect_frames(frames, _detect, "lsd", debug=None):
        if rgb.shape[:2] != (intrinsics.height, intrinsics.width):
            raise ValueError("Goal and intrinsics use different image dimensions")
        samples[frame.index] = GoalSample(frame_index=frame.index, detection=report)

    calibrated = {}
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        for event in events:
            indices = windows[event.shot_id]
            local = consensus(
                [samples[i] for i in indices], intrinsics.width, intrinsics.height
            )
            # A majority in one view cannot validate a different camera at
            # setup, contact or the end of the shot.
            anchors = {
                indices[0],
                event.last_rest_frame,
                event.first_motion_frame,
                event.last_observed_frame,
            }
            if local.status != "candidate" or not anchors.issubset(
                local.agreeing_frames
            ):
                continue
            solution = pool.submit(
                estimate_pose,
                local.opening,
                intrinsics,
                goal_width_m=base.goal_width_m,
                goal_height_m=base.goal_height_m,
            ).result()
            if solution.status == "unavailable":
                continue
            corners = np.array(
                [samples[i].detection.opening.polygon() for i in local.agreeing_frames]
            )
            jitter = np.sqrt(np.mean((corners - local.opening.polygon()) ** 2))
            calibrated[event.shot_id] = CalibrationReport(
                goal_width_m=base.goal_width_m,
                goal_height_m=base.goal_height_m,
                goal_status=local.status,
                opening=local.opening,
                intrinsics=intrinsics,
                solution=solution,
                corner_jitter_px=jitter,
            )
    return calibrated
