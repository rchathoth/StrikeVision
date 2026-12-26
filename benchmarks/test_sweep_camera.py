import math

import numpy as np
import pytest
from evaluate_session import Reference
from render_session import HEIGHT, PRINCIPAL, RADIUS, SCENE, WIDTH, project
from sweep_camera import RANGE_M, aggregate, grid, replace_measurements

from strikevision.schemas import StationaryBall


def test_grid_keeps_four_placements_in_view():
    cameras = dict(grid())
    assert len(cameras) == 27
    for camera in cameras.values():
        x, _, z = camera.position
        assert math.hypot(x, z) == pytest.approx(RANGE_M)
        assert project(SCENE["target_m"], camera) == pytest.approx(PRINCIPAL)
        for x, z in SCENE["placements_xz_m"]:
            # Project a bounding cube, which contains the entire sphere.
            cube = np.array([x, RADIUS, z]) + RADIUS * (
                2 * np.indices((2, 2, 2)).reshape(3, -1).T - 1
            )
            pixels = project(cube, camera)
            assert (pixels > 0).all()
            assert (pixels < [WIDTH, HEIGHT]).all()


def test_pool_errors_per_placement_and_pair_only_shared_predictions():
    def case(*rows):
        return {
            "results": rows,
            "placements": len(rows),
            "unmatched_observations": 0,
            "joint": {"accepted": sum("error_m" in row for row in rows)},
        }

    scores = aggregate(
        [
            case(
                {
                    "error_m": -1,
                    "goal_only_error_m": 2,
                    "low_focal_error_m": -2,
                    "high_focal_error_m": 0,
                },
                {"error_m": 1},
            ),
            case({"error_m": 3}, {"reason": "missed", "goal_only_error_m": 10}),
        ]
    )
    assert scores["complete"] == 1
    assert scores["missing"] == {"missed": 1}
    assert scores["joint"]["accepted"] == 3
    assert scores["joint"]["bias_m"] == pytest.approx(1)
    assert scores["joint"]["mae_m"] == pytest.approx(5 / 3)
    assert scores["paired_goal_only"]["mae_m"] == 2
    assert scores["paired_joint"]["bias_m"] == -1
    assert scores["focal_paired"]["error_m"]["accepted"] == 1
    empty = aggregate([case({"reason": "missed"})])
    assert empty["p95_abs_m"] is None and empty["joint"]["mae_m"] is None


def test_replay_keeps_missed_frames_and_unmeasured_diameters():
    refs = [
        Reference(
            first_frame=i,
            last_frame=i + 9,
            center_px=(i, 2),
            diameter_px=i + 10,
            distance_m=11,
        )
        for i in (0, 10, 20)
    ]
    balls = [
        StationaryBall(first_frame=11, last_frame=17, center=(9, 2)),
        StationaryBall(first_frame=20, last_frame=25, center=(21, 1), diameter_px=29),
    ]
    replay = replace_measurements(balls, refs, centers=True, diameters=True)
    assert [b.center for b in replay] == [(10, 2), (20, 2)]
    assert [b.diameter_px for b in replay] == [None, 30]
    assert balls[1].diameter_px == 29 and balls[0].center == (9, 2)
