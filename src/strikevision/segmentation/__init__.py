"""Detect stationary-ball shots in a single pass over a confirmed ball track."""

import math
from collections.abc import Iterable

from ..schemas import ShotEvent, ShotReport, TrackedFrame
from ..tracking.ball import MAX_GAP_S
from .contact import TIME_EPSILON, Contact, ContactDetector

MAX_SEGMENT_S = 4.0
REVIEW_S = 0.5


def _measured(row: TrackedFrame) -> bool:
    point = row.point
    ball = point.observation
    return (
        row.track_id is not None
        and point.source in ("full", "crop")
        and ball is not None
        and ball.measurement != "clipped"
        and point.center == ball.center
        and 0 <= ball.center[0] < row.width
        and 0 <= ball.center[1] < row.height
        and all(map(math.isfinite, ball.box_xyxy))
        and ball.box_xyxy[2] > ball.box_xyxy[0]
        and ball.box_xyxy[3] > ball.box_xyxy[1]
        and (ball.diameter_px is None or math.isfinite(ball.diameter_px))
    )


def _event(
    number: int,
    contact: Contact,
    observations: list[TrackedFrame],
    reason: str,
    review_end: int,
) -> ShotEvent:
    rest, first, last = contact.last_rest, observations[0], observations[-1]
    return ShotEvent(
        shot_id=number,
        track_id=first.track_id,
        setup=contact.setup,
        origin_px=contact.setup.center,
        last_rest_frame=rest.frame_index,
        last_rest_s=rest.timestamp_s,
        contact_s=(rest.timestamp_s + first.timestamp_s) / 2,
        first_motion_frame=first.frame_index,
        first_motion_s=first.timestamp_s,
        confirmed_frame=contact.confirmed.frame_index,
        observations=observations,
        last_observed_frame=last.frame_index,
        last_observed_s=last.timestamp_s,
        end_reason=reason,
        review_end_frame=review_end,
    )


def segment_shots(rows: Iterable[TrackedFrame]) -> ShotReport:
    """Separate launch evidence, measured motion and the source range for review."""
    shots = []
    detector = ContactDetector()
    active = review = previous = measured = None
    observations: list[TrackedFrame] = []
    count = 0

    def finish(reason):
        nonlocal active, review
        if active is not None:
            # A loss may only become apparent after several predicted frames.
            review = _event(
                len(shots) + 1, active, observations, reason, previous.frame_index
            )
            shots.append(review)
            active = None

    for count, row in enumerate(rows, 1):
        t = row.timestamp_s
        invalid = t is None or not math.isfinite(t) or bool(row.flags)
        if invalid or (
            previous is not None
            and (
                row.frame_index != previous.frame_index + 1
                or (row.width, row.height) != (previous.width, previous.height)
                or not 0 < t - previous.timestamp_s <= MAX_GAP_S + TIME_EPSILON
            )
        ):
            finish("discontinuity")
            detector = ContactDetector()
            previous = measured = review = None
            if invalid:
                continue

        if measured is not None and (
            row.track_id != measured.track_id
            or t - measured.timestamp_s > MAX_GAP_S + TIME_EPSILON
        ):
            finish("track_lost")
            detector = ContactDetector()
            measured = None
        if (
            active
            and t - active.first_motion.timestamp_s > MAX_SEGMENT_S + TIME_EPSILON
        ):
            finish("time_limit")

        previous = row
        if review is not None and t - review.last_observed_s <= REVIEW_S + TIME_EPSILON:
            review.review_end_frame = row.frame_index

        if not _measured(row):
            continue
        measured = row
        contact = detector.step(row)
        if active is not None:
            observations.append(row)
            if detector.rest is not None:
                # The settling window confirms the stop retrospectively.
                while observations[-1].frame_index > detector.rest.first_frame:
                    observations.pop()
                finish("stationary")
        if contact is not None:
            # Avoid including the next launch in a preceding review window.
            if review and review.review_end_frame >= contact.first_motion.frame_index:
                review.review_end_frame = contact.last_rest.frame_index
            review = None
            active = contact
            observations = list(contact.motion)

    finish("end_of_stream")
    return ShotReport(frame_count=count, shots=shots)
