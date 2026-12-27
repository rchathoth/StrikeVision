"""Detect a rapid, sustained departure from a measured stationary setup."""

from collections import deque
from dataclasses import dataclass
from math import dist, sqrt
from statistics import median

from ..schemas import BallCandidate, Point, StationaryBall, TrackedFrame

_REST_SECONDS = 0.15
_MIN_REST_SAMPLES = 5
_CONFIRM_SECONDS = 0.065
_CONFIRM_TIMEOUT_S = 0.20
_REST_CENTER_TOLERANCE_PX = 2.0
TIME_EPSILON = 1e-9


@dataclass(frozen=True)
class Contact:
    setup: StationaryBall
    last_rest: TrackedFrame
    motion: tuple[TrackedFrame, ...]

    @property
    def first_motion(self) -> TrackedFrame:
        return self.motion[0]

    @property
    def confirmed(self) -> TrackedFrame:
        return self.motion[-1]


@dataclass(frozen=True)
class _Sample:
    row: TrackedFrame
    time: float
    ball: BallCandidate

    @property
    def center(self) -> Point:
        return self.ball.center

    @property
    def box_size(self) -> float:
        left, top, right, bottom = self.ball.box_xyxy
        return min(right - left, bottom - top)


@dataclass(frozen=True)
class _Rest:
    setup: StationaryBall
    sample: _Sample
    scale: float
    radius_px: float
    noise_px: float


@dataclass
class _Departure:
    rest: _Rest
    motion: list[_Sample]
    travel: float

    def advance(self, sample: _Sample) -> tuple[bool, bool]:
        """Return whether the departure is viable and whether it is confirmed."""
        self.travel += dist(self.motion[-1].center, sample.center)
        self.motion.append(sample)
        origin = self.rest.setup.center
        scale = self.rest.scale
        elapsed = sample.time - self.rest.sample.time
        net = dist(origin, sample.center)
        # A short zigzag within the measured resting jitter is weak evidence
        # of a change in direction, especially on the first few small steps.
        direction_tolerance = 0.10 * scale + self.rest.noise_px * sqrt(len(self.motion))
        if (
            elapsed > _CONFIRM_TIMEOUT_S + TIME_EPSILON
            or net + direction_tolerance < 0.80 * self.travel
        ):
            return False, False
        first = self.motion[0]
        progress = net - dist(origin, first.center)
        # Later measurements must continue to move rapidly after the first jump.
        confirmed = (
            len(self.motion) >= 3
            and elapsed >= _CONFIRM_SECONDS - TIME_EPSILON
            and net >= scale * max(0.55, 8.5 * elapsed)
            and progress >= scale * 6.0 * (sample.time - first.time)
        )
        return True, confirmed


def _median_center(samples: list[_Sample]) -> Point:
    return (
        median(s.center[0] for s in samples),
        median(s.center[1] for s in samples),
    )


def _stationary(window: deque[_Sample]) -> _Rest | None:
    if len(window) < _MIN_REST_SAMPLES:
        return None
    first, last = window[0], window[-1]
    if last.time - first.time < _REST_SECONDS - TIME_EPSILON:
        return None
    if any(s.ball.measurement == "elongated" for s in window):
        return None

    sizes = [s.box_size for s in window]
    box_size = median(sizes)
    if box_size <= 0 or max(sizes) - min(sizes) > max(2.0, 0.25 * box_size):
        return None
    fits = [
        s
        for s in window
        if s.ball.measurement in ("circle", "ellipse")
        and s.ball.diameter_px is not None
    ]
    diameters = [s.ball.diameter_px for s in fits if s.ball.diameter_px is not None]
    diameter = None
    if len(diameters) >= max(3, len(window) // 2 + 1):
        fitted_size = median(diameters)
        if max(diameters) - min(diameters) <= max(1.0, 0.08 * fitted_size):
            diameter = fitted_size
    scale = diameter or box_size

    samples = list(window)
    center = _median_center(fits if diameter is not None else samples)
    deviations = [dist(center, s.center) for s in samples]
    radius = max(_REST_CENTER_TOLERANCE_PX, 0.18 * scale)
    noise = median(deviations)
    if (
        deviations[-1] > radius
        or max(deviations) > 1.5 * radius
        or sum(deviation > radius for deviation in deviations) > 1
        or noise > 0.5 * radius
    ):
        return None
    # Comparing robust endpoints separates drift from alternating center noise.
    count = max(2, len(samples) // 3)
    early, late = samples[:count], samples[-count:]
    span = median(s.time for s in late) - median(s.time for s in early)
    drift_tolerance = max(0.5, scale * span, 2 * noise / sqrt(count))
    if dist(_median_center(early), _median_center(late)) > drift_tolerance:
        return None

    setup = StationaryBall(
        first_frame=first.row.frame_index,
        last_frame=last.row.frame_index,
        center=center,
        diameter_px=diameter,
        circle_count=sum(s.ball.measurement == "circle" for s in fits),
        ellipse_count=sum(s.ball.measurement == "ellipse" for s in fits),
    )
    return _Rest(setup, last, scale, radius, noise)


class ContactDetector:
    """Consume consecutive usable observations from a single timed track."""

    def __init__(self) -> None:
        self._window: deque[_Sample] = deque(maxlen=64)
        self._rest: _Rest | None = None
        self._anchor: _Rest | None = None
        self._departure: _Departure | None = None

    @property
    def rest(self) -> StationaryBall | None:
        return self._rest.setup if self._rest is not None else None

    def step(self, row: TrackedFrame) -> Contact | None:
        time, ball = row.timestamp_s, row.point.observation
        if time is None or ball is None:
            raise ValueError("Contact detection requires timed ball observations")
        sample = _Sample(row, time, ball)

        if self._departure is not None:
            departure = self._departure
            viable, confirmed = departure.advance(sample)
            if confirmed:
                self._departure = None
                self._anchor = None
                self._window.clear()
                return Contact(
                    departure.rest.setup,
                    departure.rest.sample.row,
                    tuple(s.row for s in departure.motion),
                )
            if viable:
                return None
            self._departure = None
            # A single false start followed by a return can reuse the measured
            # setup. Sustained travel must establish a fresh stationary window.
            rest = departure.rest
            returned = departure.motion[1:]
            if all(
                dist(s.center, rest.setup.center) <= rest.radius_px for s in returned
            ):
                self._window.extend(returned[:-1])
            else:
                self._anchor = None
                self._window.clear()

        if self._rest is not None:
            rest = self._rest
            elapsed = time - rest.sample.time
            jump = dist(sample.center, rest.sample.center)
            radial = dist(sample.center, rest.setup.center)
            # The first interval can be mostly pre-contact. Cap the required
            # jump and test sustained speed on the subsequent measurements.
            jump_threshold = min(0.15, 7.5 * elapsed)
            if jump >= rest.scale * jump_threshold and radial >= max(
                0.75, 2.5 * rest.noise_px, 0.10 * rest.scale
            ):
                self._departure = _Departure(rest, [sample], radial)
                self._rest = None
                return None

        if self._anchor is not None and (
            dist(sample.center, self._anchor.setup.center) > 0.5 * self._anchor.scale
        ):
            self._anchor = None
            self._window.clear()
        self._window.append(sample)
        while (
            len(self._window) > _MIN_REST_SAMPLES
            and time - self._window[1].time >= _REST_SECONDS - TIME_EPSILON
        ):
            self._window.popleft()
        self._rest = _stationary(self._window)
        if self._anchor is None:
            self._anchor = self._rest
        return None
