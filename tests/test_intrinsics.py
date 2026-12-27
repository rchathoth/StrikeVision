from fractions import Fraction

import numpy as np
import pytest

from strikevision.calibration.intrinsics import estimate_intrinsics


def test_full_frame_projection():
    # At 100 px/mm on a 36 × 24 mm frame, a 50 mm lens gives 5000 px.
    estimate = estimate_intrinsics(3600, 2400, focal_length_35mm_equivalent_mm=50)
    k = np.asarray(estimate.matrix)
    np.testing.assert_allclose(k, [[5000, 0, 1800], [0, 5000, 1200], [0, 0, 1]])
    point = k @ [1, -0.5, 5]
    np.testing.assert_allclose(point[:2] / point[2], [2800, 700])


@pytest.mark.parametrize("scale", [1, 2])
def test_iphone_diagonal_estimate(scale):
    estimate = estimate_intrinsics(
        1920 * scale,
        1080 * scale,
        focal_length_35mm_equivalent_mm=14,
        sample_aspect_ratio=Fraction(0, 1),
    )
    f = 712.80594 * scale
    np.testing.assert_allclose(
        estimate.matrix, [[f, 0, 960 * scale], [0, f, 540 * scale], [0, 0, 1]]
    )


@pytest.mark.parametrize("rotation", [0, 90, -90, 180, 270])
def test_rotated_non_square_pixels(rotation):
    # Each encoded pixel is twice as wide as it is tall.
    estimate = estimate_intrinsics(
        1800,
        2400,
        focal_length_35mm_equivalent_mm=50,
        rotation_ccw=rotation,
        sample_aspect_ratio=Fraction(2, 1),
    )
    if rotation in (0, 180):
        assert (estimate.width, estimate.height) == (1800, 2400)
        expected = [[2500, 0, 900], [0, 5000, 1200], [0, 0, 1]]
    else:
        assert (estimate.width, estimate.height) == (2400, 1800)
        expected = [[5000, 0, 1200], [0, 2500, 900], [0, 0, 1]]
    np.testing.assert_allclose(estimate.matrix, expected)


@pytest.mark.parametrize("focal", [0, -1, float("inf"), float("nan"), 1e308])
def test_invalid_focal_length(focal):
    estimate = estimate_intrinsics(1920, 1080, focal_length_35mm_equivalent_mm=focal)
    assert estimate.reason == "invalid_focal_length"
    assert estimate.matrix is None


def test_invalid_geometry():
    with pytest.raises(ValueError, match="dimensions"):
        estimate_intrinsics(0, 1080, focal_length_35mm_equivalent_mm=14)
    estimate = estimate_intrinsics(
        1920, 1080, focal_length_35mm_equivalent_mm=14, rotation_ccw=45
    )
    assert estimate.reason == "unsupported_rotation"
    estimate = estimate_intrinsics(
        1920,
        1080,
        focal_length_35mm_equivalent_mm=14,
        sample_aspect_ratio=Fraction(-1, 2),
    )
    assert estimate.reason == "invalid_pixel_aspect_ratio"


@pytest.mark.parametrize("aspect", [0.5, 1, 2])
def test_oblique_metric_rectangle_recovers_focal(aspect):
    from test_pose import project

    from strikevision.calibration.intrinsics import goal_intrinsics
    from strikevision.schemas import Opening

    corners, _ = project((8, 2, -14), roll=0.06)
    corners[:, 0] = 960 + (corners[:, 0] - 960) / aspect
    recovered = goal_intrinsics(
        Opening.from_polygon(corners),
        1920,
        1080,
        goal_width_m=7.32,
        goal_height_m=2.44,
        pixel_aspect_ratio=aspect,
    )
    assert recovered.method == "goal_geometry"
    np.testing.assert_allclose(
        recovered.matrix, [[1000 / aspect, 0, 960], [0, 1000, 540], [0, 0, 1]]
    )


@pytest.mark.parametrize("camera", [(0, 1.22, -20), (1, 1.5, -20), (6, 2, -80)])
def test_weak_perspective_withholds_focal(camera):
    from test_pose import project

    from strikevision.calibration.intrinsics import goal_intrinsics
    from strikevision.schemas import Opening

    corners, _ = project(camera)
    recovered = goal_intrinsics(
        Opening.from_polygon(corners), 1920, 1080, goal_width_m=7.32, goal_height_m=2.44
    )
    assert recovered is None


@pytest.mark.parametrize("metadata", [None, 600])
def test_workflow_replaces_missing_or_inconsistent_focal(metadata):
    from concurrent.futures import ThreadPoolExecutor

    from test_pose import project

    from strikevision.schemas import Opening
    from strikevision.workflows.calibration import solve_view

    position = (9, 2, -13)
    corners, _ = project(position)
    intrinsics = estimate_intrinsics(
        1920, 1080, focal_length_35mm_equivalent_mm=metadata
    )
    with ThreadPoolExecutor(max_workers=1) as worker:
        solution, k = solve_view(
            worker,
            Opening.from_polygon(corners),
            intrinsics,
            1920,
            1080,
            goal_width_m=7.32,
            goal_height_m=2.44,
            pixel_aspect_ratio=1,
            corner_jitter_px=None,
        )
    assert k.method == "goal_geometry" and k.matrix[0][0] == pytest.approx(1000)
    assert solution.pose.position_m == pytest.approx(position)
