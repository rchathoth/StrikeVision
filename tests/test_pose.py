import numpy as np
import pytest

from strikevision.calibration.pose import estimate_pose
from strikevision.schemas import EstimatedIntrinsics, Opening

K = EstimatedIntrinsics(
    width=1920, height=1080, matrix=((1000, 0, 960), (0, 1000, 540), (0, 0, 1))
)


def project(position, width=7.32, height=2.44, roll=0):
    """Independent look-at projection in the product's Y-up world coordinates."""
    target = np.array([0, height / 2, 0])
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross([0, 1, 0], forward)
    right /= np.linalg.norm(right)
    down = np.cross(right, forward)
    c, s = np.cos(roll), np.sin(roll)
    axes = np.array([c * right + s * down, -s * right + c * down, forward])
    corners = np.array([[-1, 1, 0], [1, 1, 0], [1, 0, 0], [-1, 0, 0]]) * [
        width / 2,
        height,
        1,
    ]
    camera = (corners - position) @ axes.T
    pixels = 1000 * camera[:, :2] / camera[:, 2:] + [960, 540]
    return pixels, axes


@pytest.mark.parametrize("x", [-7.5, 5.0])
@pytest.mark.parametrize("dimensions", [(7.32, 2.44), (5, 2)])
def test_oblique_pose(x, dimensions):
    position = np.array([x, 2.1, -15])
    pixels, axes = project(position, *dimensions, roll=0.09)
    result = estimate_pose(
        Opening.from_polygon(pixels),
        K,
        goal_width_m=dimensions[0],
        goal_height_m=dimensions[1],
    )
    assert result.status == "estimated"
    pose = result.pose
    np.testing.assert_allclose(pose.position_m, position, atol=1e-6)
    np.testing.assert_allclose(pose.forward, axes[2], atol=1e-6)
    np.testing.assert_allclose(pose.rotation_cv, axes * [1, -1, 1], atol=1e-6)
    np.testing.assert_allclose(pose.translation_cv_m, -axes @ position, atol=1e-6)
    assert pose.reprojection_rmse_px < 1e-5


def test_noisy_pose():
    position = (6, 1.6, -13)
    pixels, _ = project(position)
    pixels += [[0.2, -0.4], [-0.3, 0.2], [0.4, 0.3], [-0.1, -0.2]]
    result = estimate_pose(Opening.from_polygon(pixels), K)
    assert result.status == "estimated"
    np.testing.assert_allclose(result.pose.position_m, position, atol=0.15)
    assert 0 < result.pose.reprojection_rmse_px < 0.5


def test_identical_front_on_solutions():
    pixels, _ = project((0, 1.22, -20))
    result = estimate_pose(Opening.from_polygon(pixels), K)
    assert result.status == "estimated"
    np.testing.assert_allclose(result.pose.position_m, [0, 1.22, -20], atol=1e-5)


def test_near_front_on_ambiguity():
    pixels, _ = project((0, 1.6, -35))
    result = estimate_pose(Opening.from_polygon(pixels), K)
    assert result.status == "ambiguous"
    assert result.pose is None
    first, second = result.alternatives
    assert first.position_m[1] > 1.5 and second.position_m[1] < 1
    assert first.reprojection_rmse_px < second.reprojection_rmse_px < 1


@pytest.mark.parametrize(
    "bad",
    [
        [(0, 0), (200, 0), (200, 0), (0, 100)],
        [(0, 0), (200, 0), (0, 100), (200, 100)],
        [(0, 0), (200, 0), (200, 100), (-1, 100)],
        [(0, 0), (200, 0), (200, 100), (0, float("nan"))],
    ],
)
def test_bad_corners(bad):
    result = estimate_pose(Opening.from_polygon(bad), K)
    assert result.reason == "invalid_opening"
    assert result.pose is None


def test_unavailable():
    pixels, _ = project((6, 1.6, -13))
    opening = Opening.from_polygon(pixels)
    assert estimate_pose(None, K).reason == "missing_opening"
    assert estimate_pose(opening, None).reason == "missing_intrinsics"
    with pytest.raises(ValueError, match="dimensions"):
        estimate_pose(opening, K, goal_height_m=0)
    invalid = K.model_copy(update={"matrix": ((0, 0, 960), (0, 1000, 540), (0, 0, 1))})
    assert estimate_pose(opening, invalid).reason == "invalid_intrinsics"
    pixels[0] += [50, -80]
    assert estimate_pose(Opening.from_polygon(pixels), K).status == "unavailable"


@pytest.mark.parametrize("x,z", [(0, -11), (-5, -12), (7, -24)])
def test_distance_from_recovered_pose(x, z):
    from strikevision.calibration.distance import estimate_distance

    position = np.array([8.0, 2.5, -30.0])
    corners, axes = project(position, roll=0.12)
    solution = estimate_pose(Opening.from_polygon(corners), K)
    camera = axes @ (np.array([x, 0.11, z]) - position)
    center = 1000 * camera[:2] / camera[2] + [960, 540]
    shot = estimate_distance(center, K, solution)
    assert shot.origin_m == pytest.approx((x, 0, z), abs=1e-5)
    assert shot.distance_m == pytest.approx(np.hypot(x, z), abs=1e-5)


def test_refinement_can_expose_a_second_pose():
    # A noisy far-field projection. Initial errors differ by 1.33 px, but
    # after refinement the cameras differ by almost 10 m with a sub-pixel tie.
    opening = Opening.from_polygon(
        [
            (858.611, 507.600),
            (1056.828, 506.759),
            (1055.922, 571.832),
            (860.859, 577.117),
        ]
    )
    result = estimate_pose(opening, K)
    assert result.status == "ambiguous" and result.pose is None
    first, second = result.alternatives
    assert np.linalg.norm(np.subtract(first.position_m, second.position_m)) > 9
    assert second.reprojection_rmse_px - first.reprojection_rmse_px < 1
