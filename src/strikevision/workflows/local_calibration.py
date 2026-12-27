"""Check for shot-local camera shifts and recover independently stationary views."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..detection.consensus import consensus, corner_tolerance
from ..ingestion.video import _frame, decoded_frames, open_video
from ..schemas import CalibrationReport, GoalSample, PoseEstimate, ShotEvent
from . import detect_frames
from .calibration import solve_view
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
        for index, raw in enumerate(decoded_frames(source, stream)):
            if index in remaining:
                remaining.remove(index)
                yield _frame(index, raw)
                if not remaining:
                    return
    if remaining:
        raise ValueError("Recording changed between tracking and local calibration")


def local_calibrations(
    path: Path, base: CalibrationReport, events: list[ShotEvent]
) -> dict[int, CalibrationReport]:
    """Reuse sparse session detections, then check the shots in one decode pass.

    A short view change can disappear between session samples. A lack of local
    detections alone does not contradict an otherwise supported global camera.
    """
    if not events or not base.image_size or base.goal_status == "ambiguous":
        return {}
    shared = base.goal_status == "candidate"

    if shared and base.opening is None:
        return {}
    width, height = base.image_size
    windows = {event.shot_id: _indices(event) for event in events}
    samples = {s.frame_index: s for s in base.samples}
    needed = set().union(*windows.values()).difference(samples)
    if needed:
        frames = _selected_frames(path, needed)
        for frame, rgb, report in detect_frames(frames, _detect, "lsd", debug=None):
            if rgb.shape[:2] != (height, width):
                raise ValueError("Goal and intrinsics use different image dimensions")
            samples[frame.index] = GoalSample(frame_index=frame.index, detection=report)

    calibrated = {}
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        for event in events:
            indices = windows[event.shot_id]
            local = consensus([samples[i] for i in indices], width, height)
            if shared:
                reference = np.array(base.opening.polygon())
                displaced = 0
                for sample in local.samples:
                    if sample.detection and sample.detection.opening:
                        quad = np.array(sample.detection.opening.polygon())
                        if np.linalg.norm(
                            quad - reference, axis=1
                        ).max() > corner_tolerance(quad, reference):
                            displaced += 1
                if local.status != "unstable" and displaced < 2:
                    continue
                # Explicitly veto using the global pose unless a separate
                # stationary view can explain this entire shot.
                calibrated[event.shot_id] = base.model_copy(
                    update={
                        "goal_status": "unstable",
                        "opening": None,
                        "samples": [],
                        "corner_jitter_px": None,
                        "solution": PoseEstimate(
                            status="unavailable", reason="missing_opening"
                        ),
                    }
                )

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
            corners = np.array(
                [samples[i].detection.opening.polygon() for i in local.agreeing_frames]
            )
            jitter = np.sqrt(np.mean((corners - local.opening.polygon()) ** 2))
            solution, intrinsics = solve_view(
                pool,
                local.opening,
                base.intrinsics,
                width,
                height,
                goal_width_m=base.goal_width_m,
                goal_height_m=base.goal_height_m,
                pixel_aspect_ratio=base.pixel_aspect_ratio,
                corner_jitter_px=jitter,
            )
            calibrated[event.shot_id] = CalibrationReport(
                image_width=width,
                image_height=height,
                pixel_aspect_ratio=base.pixel_aspect_ratio,
                goal_width_m=base.goal_width_m,
                goal_height_m=base.goal_height_m,
                goal_status=local.status,
                opening=local.opening,
                intrinsics=intrinsics,
                solution=solution,
                corner_jitter_px=jitter,
            )
    return calibrated
