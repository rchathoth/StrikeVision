"""One timestamp-aware constant-acceleration Kalman filter in upright pixels."""

from collections.abc import Callable
from math import log

import numpy as np

from ..schemas import BallCandidate, TrackPoint

MAX_GAP_S = 0.14
CONFIRM_COUNT = 3
Crop = Callable[[tuple[int, int, int, int]], list[BallCandidate]]


def extent(ball):
    left, top, right, bottom = ball.box_xyxy
    return max(right - left, bottom - top)


class BallTracker:
    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.time = None
        self.track_id = 0
        self.active = False
        self.crop_attempted = False

    def _start(self, ball, t):
        self.track_id += 1
        self.active = True
        self.hits = 1
        self.last_seen = t
        self.size = extent(ball)
        self.state = np.array([*ball.center, 0.0, 0.0, 0.0, 0.0])
        self.cov = np.diag(
            [4.0, 4.0, *[(10 * self.size) ** 2] * 2, *[(100 * self.size) ** 2] * 2]
        )

    def _predict(self, dt):
        transition = np.eye(6)
        transition[:4, 2:] += np.eye(4) * dt
        transition[:2, 4:] = np.eye(2) * dt**2 / 2
        # Process noise grows with projected size and time between samples.
        jerk = np.vstack([np.eye(2) * dt**3 / 6, np.eye(2) * dt**2 / 2, np.eye(2) * dt])
        self.state = transition @ self.state
        self.cov = (
            transition @ self.cov @ transition.T
            + (1200 * self.size) ** 2 * jerk @ jerk.T
        )

    def _correct(self, ball, t):
        dt = t - self.last_seen
        residual = ball.center - self.state[:2]
        if (
            self.hits >= CONFIRM_COUNT
            and np.linalg.norm(self.velocity) < 3 * self.size
            and np.linalg.norm(residual) > max(0.35, 10 * dt) * self.size
        ):
            # A sudden velocity change can move a settled track outside its
            # next gate. Allow an impulse at the preceding observation rather
            # than extrapolating a large, persistent acceleration through a gap.
            impulse = np.vstack([dt * np.eye(2), np.eye(2), np.zeros((2, 2))])
            self.cov += (self.size / dt) ** 2 * impulse @ impulse.T
        self.hits += 1
        variance = max(1.5, 0.06 * extent(ball)) ** 2
        gain = self.cov[:, :2] @ np.linalg.inv(self.cov[:2, :2] + np.eye(2) * variance)
        self.state += gain @ residual
        self.cov -= gain @ self.cov[:2]
        self.size = extent(ball)
        self.last_seen = t

    def _choose(self, candidates):
        # A floor permits sudden departure from rest. Cap the search after misses.
        gate = min(3 * self.size, max(1.35 * self.size, 3 * np.sqrt(self.cov[0, 0])))
        best, cost = None, float("inf")
        for ball in candidates:
            distance = np.linalg.norm(ball.center - self.state[:2])
            ratio = extent(ball) / self.size
            if distance > gate or not 0.5 <= ratio <= 2:
                continue
            # A sudden loss of area on one axis suggests partial occlusion.
            if ratio < 0.8 and ball.measurement == "elongated":
                continue
            score = distance / gate + 0.35 * abs(log(ratio)) - 0.25 * ball.confidence
            if score < cost:
                best, cost = ball, score
        return best

    def _window(self):
        side = min(self.width, self.height, max(256, round(16 * self.size)))
        x, y = self.state[:2]
        left = max(0, min(self.width - side, round(x - side / 2)))
        top = max(0, min(self.height - side, round(y - side / 2)))
        return left, top, left + side, top + side

    def step(
        self, t: float | None, candidates: list[BallCandidate], crop: Crop | None = None
    ) -> TrackPoint:
        self.crop_attempted = False
        if t is None or (self.time is not None and t <= self.time):
            self.active = False
            self.time = None
            return TrackPoint(source="missing")
        previous, self.time = self.time, t
        if self.active:
            if t - self.last_seen > MAX_GAP_S:
                self.active = False
            else:
                self._predict(t - previous)
        source = "full"
        if self.active:
            ball = self._choose(candidates)
            if self.hits < CONFIRM_COUNT and ball is None:
                self.active = False
                return self._acquire(candidates, t)
            if (
                self.hits >= CONFIRM_COUNT
                and crop
                and (ball is None or ball.measurement == "elongated")
            ):
                self.crop_attempted = True
                local = self._choose(crop(self._window()))
                if local and (not ball or local.measurement != "elongated"):
                    source, ball = "crop", local
            if ball is None:
                x, y = self.state[:2]
                if 0 <= x < self.width and 0 <= y < self.height:
                    return TrackPoint(source="predicted", center=(x, y))
                self.active = False
                return TrackPoint(source="missing")
            self._correct(ball, t)
        else:
            return self._acquire(candidates, t)
        # Keep evidence distinct from the filtered position used for association.
        return TrackPoint(source=source, center=ball.center, observation=ball)

    def _acquire(self, candidates, t):
        ball = max(candidates, key=lambda b: b.confidence, default=None)
        if ball is None:
            return TrackPoint(source="missing")
        self._start(ball, t)
        return TrackPoint(source="full", center=ball.center, observation=ball)

    @property
    def velocity(self):
        return self.state[2:4]
