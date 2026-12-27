from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from strikevision.foot import (
    PoseFrame,
    PoseLandmark,
    infer_foot,
    is_retrieval,
    read_poses,
    video_poses,
)
from strikevision.schemas import (
    BallCandidate,
    ShotEvent,
    StationaryBall,
    TrackedFrame,
    TrackPoint,
)


def _shot() -> ShotEvent:
    origin = (100.0, 100.0)
    first_motion = TrackedFrame(
        frame_index=62,
        timestamp_s=1.02,
        width=240,
        height=160,
        flags=[],
        track_id=1,
        point=TrackPoint(source="full", center=(110.0, 100.0)),
        crop_attempted=False,
    )
    return ShotEvent(
        shot_id=1,
        track_id=1,
        setup=StationaryBall(
            first_frame=45,
            last_frame=58,
            center=origin,
            diameter_px=12,
            circle_count=14,
            ellipse_count=0,
        ),
        origin_px=origin,
        last_rest_frame=58,
        last_rest_s=0.98,
        contact_s=1.0,
        first_motion_frame=62,
        first_motion_s=1.02,
        confirmed_frame=66,
        observations=[first_motion],
        last_observed_frame=66,
        last_observed_s=1.08,
        end_reason="end_of_stream",
        review_end_frame=66,
    )


def _poses(left: list[int], right: list[int]) -> list[PoseFrame]:
    def joint(x, y):
        return PoseLandmark(x=x, y=y, visibility=0.95)

    return [
        PoseFrame(
            frame_index=index,
            timestamp_s=index / 100 + 0.4,
            width=240,
            height=160,
            left_ankle=joint(lx - 11, 91),
            left_toe=joint(lx, 98),
            right_ankle=joint(rx - 11, 93),
            right_toe=joint(rx, 101),
        )
        for index, (lx, rx) in enumerate(zip(left, right, strict=True), 52)
    ]


_SWING = [65, 70, 78, 87, 94, 100, 102, 111, 122, 126, 129]
_PLANT = [96] * len(_SWING)


@pytest.mark.parametrize("foot", ["left", "right"])
def test_proximity_and_swing_separate_kick_from_nearby_plant(foot):
    left, right = (_SWING, _PLANT) if foot == "left" else (_PLANT, _SWING)
    result = infer_foot(_shot(), _poses(left, right))
    assert result.foot == foot
    assert result.reason is None


def test_both_feet_close_and_moving_are_ambiguous():
    result = infer_foot(_shot(), _poses(_SWING, _SWING))
    assert result.foot == "unknown"
    assert result.reason == "ambiguous_foot_contact"


def test_stationary_and_distant_feet_cannot_corroborate_contact():
    result = infer_foot(_shot(), _poses(_PLANT, [x + 65 for x in _SWING]))
    assert result.foot == "unknown"
    assert result.reason == "no_corroborated_foot_contact"


def test_an_isolated_contact_landmark_does_not_corroborate_contact():
    swing = [50, 60, 70, 75, 100, 75, 70, 65, 60, 55, 50]
    result = infer_foot(_shot(), _poses(swing, _PLANT))
    assert result.reason == "no_corroborated_foot_contact"


def test_missing_or_occluded_alternative_foot_is_unknown():
    assert infer_foot(_shot(), []).reason == "missing_pose"
    poses = _poses(_SWING, _PLANT)
    for pose in poses:
        pose.right_ankle.visibility = 0.3
    assert infer_foot(_shot(), poses).reason == "insufficient_visible_pose"


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"height": 161}, "pose_geometry_mismatch"),
        ({"timestamp_s": 0.9815}, "pose_timing_mismatch"),
    ],
)
def test_pose_source_must_match_ball_tracking(changes, reason):
    poses = _poses(_SWING, _PLANT)
    poses[6] = poses[6].model_copy(update=changes)
    assert infer_foot(_shot(), poses).reason == reason


def test_pose_jsonl_round_trip_and_contextual_validation(tmp_path):
    path = tmp_path / "poses.jsonl"
    poses = _poses(_SWING, _PLANT)
    path.write_text(
        "\n".join(pose.model_dump_json(exclude_none=True) for pose in poses) + "\n"
    )
    assert read_poses(path) == poses
    with path.open("a") as stream:
        stream.write('{"frame_index": ')
    with pytest.raises(ValueError, match=r"poses.jsonl, line 12"):
        read_poses(path)


def test_video_poses_requires_local_model_only_when_there_are_shots(tmp_path):
    model = tmp_path / "missing.task"
    assert video_poses(Path("video.mov"), model, []) == []
    with pytest.raises(ValueError, match="Expected a local MediaPipe pose model"):
        video_poses(Path("video.mov"), model, [_shot()])


def test_video_pose_window_uses_capture_clock_and_keeps_source_pts(
    monkeypatch, tmp_path
):
    from strikevision import foot
    from strikevision.ingestion import video

    image = np.zeros((160, 240, 3), dtype=np.uint8)

    def frames(path, *, fixed):
        assert not fixed
        for index, time in enumerate((1.6, 1.8, 2.0, 2.2, 2.4, 2.6)):
            yield SimpleNamespace(
                index=index,
                timestamp=time,
                flags=["geometry_change"] if index == 2 else [],
                upright=lambda: image,
            )

    class Pool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def submit(self, handler, *args):
            return SimpleNamespace(result=lambda: handler(*args))

    monkeypatch.setattr(video, "read_frames", frames)
    monkeypatch.setattr(foot, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(foot, "_load_landmarker", lambda model: None)
    monkeypatch.setattr(
        foot,
        "_detect_frame",
        lambda rgb, index, time: PoseFrame(
            frame_index=index, timestamp_s=time, width=240, height=160
        ),
    )
    model = tmp_path / "pose.task"
    model.touch()

    poses = video_poses(Path("video.mov"), model, [_shot()], capture_time_scale=0.5)

    assert [pose.frame_index for pose in poses] == [1, 3, 4]
    assert [pose.timestamp_s for pose in poses] == [1.8, 2.2, 2.4]


def _retrieval(wrist="left_wrist", *, competing_foot=False):
    shot = _shot()
    poses = _poses(_SWING if competing_foot else _PLANT, _PLANT)
    for index in range(63, 82):
        poses.append(
            PoseFrame(
                frame_index=index, timestamp_s=index / 100 + 0.4, width=240, height=160
            )
        )

    observations = []
    for pose in poses:
        index, time = pose.frame_index, pose.timestamp_s
        if index < shot.last_rest_frame:
            continue
        x = 100 + max(0.0, time - 1.0) * 190
        setattr(pose, wrist, PoseLandmark(x=x + 2, y=94, visibility=0.95))
        if index < shot.first_motion_frame:
            continue
        ball = BallCandidate(
            box_xyxy=(x - 6, 94, x + 6, 106),
            confidence=0.9,
            center=(x, 100),
            diameter_px=12,
            measurement="circle",
        )
        observations.append(
            TrackedFrame(
                frame_index=index,
                timestamp_s=time,
                width=240,
                height=160,
                flags=[],
                track_id=shot.track_id,
                point=TrackPoint(source="full", center=ball.center, observation=ball),
                crop_attempted=False,
            )
        )
    return shot.model_copy(update={"observations": observations}), poses


@pytest.mark.parametrize("wrist", ["left_wrist", "right_wrist"])
def test_same_hand_visible_from_rest_through_measured_ball_movement_is_retrieval(wrist):
    shot, poses = _retrieval(wrist)
    assert is_retrieval(shot, poses)


@pytest.mark.parametrize(
    "issue", ["before", "after", "visibility", "switch", "predicted", "offset"]
)
def test_isolated_ambiguous_or_unmeasured_hand_evidence_is_not_retrieval(issue):
    shot, poses = _retrieval()
    if issue == "before":
        poses = [pose for pose in poses if pose.frame_index > shot.last_rest_frame]
    elif issue == "after":
        poses = [pose for pose in poses if pose.timestamp_s <= 1.09]
    elif issue == "visibility":
        poses[14].left_wrist.visibility = 0.5
    elif issue == "switch":
        for pose in poses[14:]:
            pose.left_wrist, pose.right_wrist = None, pose.left_wrist
    elif issue == "offset":
        # Close in projection, while the wrist moves to the opposite side of the ball.
        for pose in poses[14:]:
            pose.left_wrist.y = 108
    else:
        shot.observations[5].point.source = "predicted"
    assert not is_retrieval(shot, poses)


def test_competing_kicking_foot_prevents_retrieval_filter():
    shot, poses = _retrieval(competing_foot=True)
    assert infer_foot(shot, poses).foot == "left"
    assert not is_retrieval(shot, poses)


def test_visible_swing_vetoes_retrieval_even_with_occluded_alternative():
    shot, poses = _retrieval(competing_foot=True)
    for pose in poses:
        pose.right_toe = None

    assert infer_foot(shot, poses).reason == "insufficient_visible_pose"
    assert not is_retrieval(shot, poses)


def test_foot_landmarks_that_collapse_near_contact_are_not_support():
    poses = _poses(_SWING, _PLANT)
    for pose in poses[3:]:
        pose.left_ankle = pose.left_toe

    assert infer_foot(_shot(), poses).foot == "unknown"


def test_long_landmark_span_crossing_ball_is_not_contact():
    poses = _poses([65] * len(_SWING), _PLANT)
    for pose in poses[5:7]:
        pose.left_toe.x = 123

    assert infer_foot(_shot(), poses).foot == "unknown"


def test_foot_approach_across_long_pose_occlusion_is_unknown():
    poses = _poses(_SWING, _PLANT)
    shot = _shot()
    # Retain distant evidence and two plausible near samples 80 ms later.
    poses = [poses[0], poses[8], poses[9]]
    poses[1].left_toe.x, poses[1].left_ankle.x = 100, 89
    poses[2].left_toe.x, poses[2].left_ankle.x = 101, 90

    assert infer_foot(shot, poses).foot == "unknown"


def test_foot_reaching_origin_after_ball_departed_is_unknown():
    poses = _poses(_SWING, _PLANT)
    for pose in poses:
        pose.timestamp_s += 0.07
        pose.frame_index += 7

    assert infer_foot(_shot(), poses).foot == "unknown"
