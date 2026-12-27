"""Combine repeatable proposals for one stationary camera, in upright pixels."""

import numpy as np

from strikevision.schemas import GoalSample, Opening, VideoGoalReport


def corner_tolerance(a, b):
    """Allow corner jitter relative to the smaller projected post height."""

    def height(q):
        return np.linalg.norm(q[..., [3, 2], :] - q[..., [0, 1], :], axis=-1).mean(
            axis=-1
        )

    return np.maximum(
        3.0, 0.055 * np.minimum(height(np.asarray(a)), height(np.asarray(b)))
    )


def _drift(accepted, tolerance):
    """Check sustained coherent drift, including a move and return."""
    if len(accepted) < 4:
        return False
    span = max(2, len(accepted) // 3)
    start = np.median(accepted[:span], axis=0)
    movement = np.median(accepted[-span:], axis=0) - start
    if np.linalg.norm(movement, axis=1).max() > tolerance:
        return True
    # A coherent pan or zoom has sub-threshold movement in each individual
    # corner but shifts multiple corners together over successive samples.
    for index in range(2, len(accepted) - 1):
        before, after = accepted[index - 2 : index], accepted[index : index + 2]
        shift = np.linalg.norm(after.mean(axis=0) - before.mean(axis=0), axis=1)
        noise = np.maximum(
            np.linalg.norm(before[1] - before[0], axis=1),
            np.linalg.norm(after[1] - after[0], axis=1),
        )
        if (shift > np.maximum(3, 2 * noise)).sum() >= 3:
            return True
    return np.median(np.linalg.norm(movement, axis=1)) > 3


def consensus(samples: list[GoalSample], width: int, height: int) -> VideoGoalReport:
    result = VideoGoalReport(
        width=width, height=height, status="not_found", samples=samples
    )
    visible = [
        s
        for s in samples
        if s.detection and s.detection.status == "candidate" and s.detection.opening
    ]
    ambiguous = sum(
        bool(s.detection and s.detection.status == "ambiguous") for s in samples
    )
    if ambiguous and ambiguous * 2 >= len(samples):
        result.status = "ambiguous"
        return result
    if not visible:
        if any(s.detection and s.detection.status == "ambiguous" for s in samples):
            result.status = "ambiguous"
        elif not any(s.detection for s in samples):
            result.status = "insufficient_evidence"
        return result

    quads = np.array([s.detection.opening.polygon() for s in visible])
    # Compare the worst corresponding corner to both projected post scales.
    separation = np.linalg.norm(quads[:, None] - quads[None, :], axis=3).max(axis=2)
    tolerance = corner_tolerance(quads[:, None], quads[None, :])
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
    drift = _drift(accepted, tolerance[seed, seed])
    if persistent or drift or (len(visible) >= 3 and count * 2 <= len(visible)):
        result.status = "unstable"
    elif count < 3 or count * 2 <= len(samples):
        result.status = "insufficient_evidence"
    else:
        result.status = "candidate"
        result.opening = Opening.from_polygon(center)
    return result
