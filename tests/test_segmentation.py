import pytest

from strikevision.schemas import BallCandidate, TrackedFrame, TrackPoint
from strikevision.segmentation import segment_shots

SETUP_X = 100
DIAMETER = 20


def _frames(positions, fps=60, *, predicted=(), diameter=DIAMETER):
    for i, x in enumerate(positions):
        center = (x, 200) if x is not None else None
        track_id = 1 if center is not None else None
        if x is None:
            point = TrackPoint(source="missing")
        elif i in predicted:
            point = TrackPoint(source="predicted", center=center)
        else:
            radius = diameter / 2
            candidate = BallCandidate(
                box_xyxy=(x - radius, 200 - radius, x + radius, 200 + radius),
                confidence=0.9,
                center=center,
                diameter_px=diameter,
                measurement="circle",
            )
            point = TrackPoint(source="full", center=center, observation=candidate)
        yield TrackedFrame(
            frame_index=i,
            timestamp_s=i / fps,
            width=1280,
            height=720,
            flags=[],
            track_id=track_id,
            point=point,
            crop_attempted=False,
        )


def _launch(fps=60):
    return [SETUP_X + i * 20 * DIAMETER / fps for i in range(1, fps // 3 + 1)]


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_sustained_launch_localizes_contact_and_closes_at_eof(fps):
    first_motion = fps // 2
    positions = [SETUP_X] * first_motion + _launch(fps)

    report = segment_shots(_frames(positions, fps))

    assert report.frame_count == len(positions)
    (shot,) = report.shots
    assert shot.track_id == 1
    assert shot.setup.last_frame == first_motion - 1
    assert shot.setup.center == pytest.approx((SETUP_X, 200))
    assert shot.first_motion_frame == first_motion
    assert shot.contact_s == pytest.approx((first_motion - 0.5) / fps)
    assert shot.last_observed_frame == len(positions) - 1
    assert shot.review_end_frame == len(positions) - 1
    assert shot.end_reason == "end_of_stream"


def test_rearms_for_a_second_kick_from_the_same_spot():
    rest = [SETUP_X] * 36
    outbound = _launch()
    # Return the ball gradually and let it settle at the original setup.
    retrieval = [outbound[-1] - i for i in range(1, int(outbound[-1] - SETUP_X) + 1)]
    positions = rest + outbound + retrieval + rest + outbound

    first, second = segment_shots(_frames(positions)).shots

    assert first.setup.center == pytest.approx(second.setup.center, abs=1)
    assert first.track_id == second.track_id == 1
    assert first.first_motion_frame == len(rest)
    assert second.first_motion_frame == len(positions) - len(outbound)
    assert first.end_reason == "stationary"
    assert first.last_observed_frame <= first.review_end_frame
    assert first.review_end_frame < second.first_motion_frame


@pytest.mark.parametrize(
    "positions",
    [
        [SETUP_X - 0.7, SETUP_X + 0.7] * 45,
        [SETUP_X] * 30 + [SETUP_X + i / 2 for i in range(1, 61)],
        [SETUP_X] * 30 + [SETUP_X + 45] + [SETUP_X] * 30,
        _launch() + [SETUP_X + (i + 1) * 20 * DIAMETER / 60 for i in range(20, 50)],
    ],
    ids=["jitter", "slow-retrieval", "isolated-outlier", "no-prior-rest"],
)
def test_motion_without_a_sustained_launch_from_rest_is_not_a_shot(positions):
    assert segment_shots(_frames(positions)).shots == []


def test_predicted_launch_does_not_count_as_a_kick():
    rest = [SETUP_X] * 30
    movement = _launch()
    predicted = range(len(rest), len(rest) + len(movement))
    positions = rest + movement + rest

    assert segment_shots(_frames(positions, predicted=predicted)).shots == []


@pytest.mark.parametrize("boundary", ["time", "id", "loss"])
def test_boundary_closes_active_shot_without_reusing_old_setup(boundary):
    rest = [SETUP_X] * 30
    outbound = _launch()
    beyond_boundary = [outbound[-1] + i * 20 * DIAMETER / 60 for i in range(1, 21)]
    if boundary == "loss":
        beyond_boundary = [None] * 30 + beyond_boundary

    frames = list(_frames(rest + outbound + beyond_boundary))
    split = len(rest) + len(outbound)
    expected_reason = "track_lost"
    if boundary == "time":
        for frame in frames[split:]:
            frame.timestamp_s += 1
        expected_reason = "discontinuity"
    elif boundary == "id":
        for frame in frames[split:]:
            frame.track_id = 2

    (shot,) = segment_shots(iter(frames)).shots

    assert shot.track_id == 1
    assert shot.last_observed_frame == split - 1
    assert shot.end_reason == expected_reason


@pytest.mark.parametrize("boundary", ["time", "id"])
def test_setup_cannot_confirm_motion_across_boundary(boundary):
    rest = [SETUP_X] * 30
    frames = list(_frames(rest + _launch()))
    for frame in frames[len(rest) :]:
        if boundary == "time":
            frame.timestamp_s += 1
        else:
            frame.track_id = 2

    assert segment_shots(iter(frames)).shots == []


def test_short_gaps_preserve_contact_bracket_and_only_measured_evidence():
    rows = list(_frames([SETUP_X] * 30 + _launch() + [None] * 60, predicted={30, 32}))
    rows[31].point.source = "crop"
    rows[32].point.source = "foreground"
    (shot,) = segment_shots(rows).shots
    assert shot.contact_s == pytest.approx((29 + 31) / 120)
    assert shot.first_motion_frame == 31
    assert shot.confirmed_frame > 32
    assert [r.frame_index for r in shot.observations] == [31, *range(33, 50)]
    assert shot.end_reason == "track_lost"
    assert shot.last_observed_frame == 49
    assert shot.review_end_frame == 79


@pytest.mark.parametrize(
    "issue", ["flag", "index", "missing_time", "reversed_time", "size"]
)
def test_discontinuities_do_not_bridge_contact(issue):
    rows = list(_frames([SETUP_X] * 30 + _launch()))
    row = rows[30]
    if issue == "flag":
        row.flags = ["corrupt"]
    elif issue == "index":
        row.frame_index += 1
    elif issue == "missing_time":
        row.timestamp_s = None
    elif issue == "reversed_time":
        row.timestamp_s = 0
    else:
        row.width *= 2
    assert segment_shots(rows).shots == []


def test_motion_must_continue_after_initial_jump():
    assert not segment_shots(_frames([100] * 30 + [130] * 30)).shots


def test_noisy_small_ball_recovers_setup_after_isolated_false_start():
    fps, diameter, launch_frame = 120, 8, 55
    jitter = (0.55, -0.7, 0.4, -0.35, 0.7, -0.55, 0.1)
    positions = [
        SETUP_X
        + max(0, i - launch_frame + 1) * 18 * diameter / fps
        + jitter[i % len(jitter)]
        for i in range(launch_frame + 30)
    ]
    positions[launch_frame - 7] += 3.5

    (shot,) = segment_shots(_frames(positions, fps, diameter=diameter)).shots

    assert shot.first_motion_frame == pytest.approx(launch_frame, abs=2)
    assert shot.setup.center == pytest.approx((SETUP_X, 200), abs=1)


@pytest.mark.parametrize("roll_speed", [0, 2.8], ids=["stationary", "slow-roll"])
def test_small_ball_jitter_does_not_turn_rest_or_slow_rolling_into_kick(roll_speed):
    fps, diameter = 120, 8
    jitter = (0.9, -1.0, 0.4, -0.5, 0.7, -0.8, 0.25)
    positions = [
        SETUP_X + max(0, i - 50) * roll_speed * diameter / fps + jitter[i % len(jitter)]
        for i in range(150)
    ]
    positions[43] += 3.5

    assert not segment_shots(_frames(positions, fps, diameter=diameter)).shots


def test_review_stops_before_next_launch_and_discontinuities():
    rest = [SETUP_X] * 15
    positions = rest + _launch() + [None] + rest + _launch() + [None] * 10
    rows = list(_frames(positions))
    rows[-5].flags = ["possible_gap"]
    first, second = segment_shots(rows).shots
    assert first.review_end_frame == second.last_rest_frame
    assert second.review_end_frame == rows[-6].frame_index


def test_partial_first_step_when_contact_falls_between_frames():
    # The ball moves only 0.2 diameters before the first post-kick sample.
    motion = [104 + 12 * i for i in range(10)]
    (shot,) = segment_shots(_frames([100] * 15 + motion, fps=30)).shots
    assert shot.first_motion_frame == 15


def test_review_includes_exact_half_second_on_source_clock():
    rows = _frames([100] * 17 + _launch() + [None] * 40)
    (shot,) = segment_shots(rows).shots
    assert shot.last_observed_frame == 36
    assert shot.review_end_frame == 66


def test_continuous_motion_is_bounded_and_does_not_retrigger():
    # Keep the ball in view for five seconds without another rest.
    positions = [100] * 30 + [100 + 6 * i for i in range(1, 151)]
    (shot,) = segment_shots(_frames(positions, fps=30)).shots
    assert shot.end_reason == "time_limit"
    assert shot.last_observed_s - shot.first_motion_s == pytest.approx(4)


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_gradual_launch_recovers_the_stationary_departure_time(fps):
    departure = 0.537
    positions = [
        SETUP_X + 32 * DIAMETER * max(0, i / fps - departure) ** 2
        for i in range(round(0.9 * fps))
    ]

    (shot,) = segment_shots(_frames(positions, fps)).shots

    assert shot.last_rest_s <= departure <= shot.first_motion_s
    assert abs(shot.contact_s - departure) <= 0.5 / fps
    assert shot.setup.center == (SETUP_X, 200)
    assert shot.observations[0].frame_index == shot.first_motion_frame
    assert len(shot.observations) > 3


def test_existing_rolling_motion_does_not_use_an_old_stationary_setup():
    positions = [SETUP_X] * 30 + [SETUP_X + i for i in range(1, 31)]
    start = positions[-1]
    positions += [start + i * DIAMETER / 3 for i in range(1, 31)]

    assert not segment_shots(_frames(positions)).shots


def test_confirmed_fast_launch_recovers_a_small_measured_first_step():
    # Just under the initial jump threshold, then sustained linear motion.
    positions = [SETUP_X] * 48 + [SETUP_X + 1.1 + 3 * i for i in range(15)]
    (shot,) = segment_shots(_frames(positions, 120)).shots
    assert shot.first_motion_frame == 48
    assert shot.setup.last_frame == 47
    assert shot.observations[0].point.center == (101.1, 200)
    assert shot.last_rest_s < (48 - 1.1 / 3) / 120 < shot.first_motion_s


def test_unrelated_rest_jitter_does_not_move_a_confirmed_jump_earlier():
    positions = [SETUP_X] * 47 + [SETUP_X + 1.1] + _launch(120)
    (shot,) = segment_shots(_frames(positions, 120)).shots
    assert shot.first_motion_frame == 48
