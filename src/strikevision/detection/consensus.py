"""Combine repeatable proposals for one stationary camera, in upright pixels."""

import numpy as np

from strikevision.schemas import GoalSample, Opening, VideoGoalReport


def consensus(samples: list[GoalSample], width: int, height: int) -> VideoGoalReport:
    result = VideoGoalReport(
        width=width, height=height, status="not_found", samples=samples
    )
    visible = [s for s in samples if s.detection and s.detection.opening]
    if not visible:
        if any(s.detection and s.detection.status == "ambiguous" for s in samples):
            result.status = "ambiguous"
        elif not any(s.detection for s in samples):
            result.status = "insufficient_evidence"
        return result

    quads = np.array([s.detection.opening.polygon() for s in visible])
    heights = np.linalg.norm(quads[:, [3, 2]] - quads[:, [0, 1]], axis=2).mean(axis=1)
    # Compare the worst corresponding corner to both projected post scales.
    separation = np.linalg.norm(quads[:, None] - quads[None, :], axis=3).max(axis=2)
    tolerance = np.maximum(3.0, 0.055 * np.minimum(heights[:, None], heights[None, :]))
    neighbors = separation <= tolerance
    seed = int(neighbors.sum(axis=1).argmax())
    mask = neighbors[seed].copy()
    center = np.median(quads[mask], axis=0)
    deviation = np.linalg.norm(quads - center, axis=2).max(axis=1)
    mask &= deviation <= tolerance[seed]
    accepted = quads[mask]
    count = len(accepted)
    if not count:
        result.status = "unstable"
        return result
    center = np.median(accepted, axis=0)
    result.agreeing_frames = [s.frame_index for s, ok in zip(visible, mask) if ok]
    result.max_deviation_px = float(np.linalg.norm(accepted - center, axis=2).max())

    # A coherent second view or gradual drift must not be averaged into the goal.
    competing = neighbors[~mask][:, ~mask]
    persistent = competing.sum(axis=1).max(initial=0) >= 2
    drift = False
    if count >= 4:
        k = max(2, count // 3)
        movement = np.median(accepted[-k:], axis=0) - np.median(accepted[:k], axis=0)
        drift = np.linalg.norm(movement, axis=1).max() > tolerance[seed, seed]
    if persistent or drift or (len(visible) >= 3 and count * 2 <= len(visible)):
        result.status = "unstable"
    elif count < 3 or count * 2 <= len(samples):
        result.status = "insufficient_evidence"
    else:
        result.status = "candidate"
        result.opening = Opening.from_polygon(center)
    return result
