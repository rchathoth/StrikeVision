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
