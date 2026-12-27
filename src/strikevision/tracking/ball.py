"""One timestamp-aware constant-acceleration Kalman filter in upright pixels."""

from collections import deque
from collections.abc import Callable
from math import dist, isfinite, log, sqrt
from statistics import median

import numpy as np

from ..schemas import BallCandidate, TrackPoint

MAX_GAP_S = 0.14
CONFIRM_COUNT = 3
_TIME_EPSILON = 1e-9
Crop = Callable[[tuple[int, int, int, int]], list[BallCandidate]]


def ball_size(ball):
    left, top, right, bottom = ball.box_xyxy
    return ball.diameter_px or min(right - left, bottom - top)


def _variance(ball):
    return max(1.5, 0.06 * ball_size(ball)) ** 2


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
        self.last_center = ball.center
        self.size = ball_size(ball)
        self.provisional = None
        self.lateral_residuals = deque(maxlen=6)
        self.recent_centers = deque([(t, ball.center)], maxlen=3)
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
        direction = self._direction()
        if direction is not None:
            self.lateral_residuals.append(abs(residual @ direction))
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
        variance = _variance(ball)
        gain = self.cov[:, :2] @ np.linalg.inv(self.cov[:2, :2] + np.eye(2) * variance)
        self.state += gain @ residual
        self.cov -= gain @ self.cov[:2]
        self.size = ball_size(ball)
        self.last_seen = t
        self.last_center = ball.center
        self.provisional = None
        self.recent_centers.append((t, ball.center))

    def _usable(self, ball):
        x, y = ball.center
        left, top, right, bottom = ball.box_xyxy
        size = ball_size(ball)
        return (
            0 <= x < self.width
            and 0 <= y < self.height
            and all(map(isfinite, ball.box_xyxy))
            and left < right
            and top < bottom
            and isfinite(size)
            and size > 0
        )

    def _direction(self):
        speed = np.linalg.norm(self.velocity)
        if self.hits >= CONFIRM_COUNT and speed >= 3 * self.size:
            # Unit normal to the predicted velocity for cross-track error.
            x, y = self.velocity / speed
            return np.array([-y, x])
        return None

    def _observed_velocity(self):
        if len(self.recent_centers) < 3:
            return self.velocity
        before, first = self.recent_centers[0]
        after, last = self.recent_centers[-1]
        return (np.asarray(last) - first) / (after - before)

    def _accelerating_center(self, t):
        if len(self.recent_centers) < 3:
            return None
        (t0, a), (t1, b), (t2, c) = self.recent_centers
        if dist(a, c) < 2 * max(1.5, 0.06 * self.size):
            return None
        previous = (np.asarray(b) - a) / (t1 - t0)
        latest = (np.asarray(c) - b) / (t2 - t1)
        change = latest - previous
        # Extend longitudinal acceleration only when both measured intervals
        # provide evidence of outward movement and increasing speed.
        speed = np.linalg.norm(latest)
        if speed == 0 or previous @ latest <= 0 or change @ latest <= 0:
            return None
        along = latest / speed
        acceleration = 2 * (change @ along) / (t2 - t0)
        delay = t - t2
        return c + (latest + 0.5 * acceleration * (t2 - t1 + delay) * along) * delay

    def _choose(self, candidates, t, *, recovery=False):
        # Reserve the wide search for a new departure or a corroborated change.
        speed = np.linalg.norm(self.velocity)
        normal = self._direction()
        prediction = self.state[:2]
        extrapolated = prediction
        if normal is not None:
            along = self.velocity / speed
            measured = self.last_center + self._observed_velocity() * (
                t - self.last_seen
            )
            extrapolated = prediction + along * ((measured - prediction) @ along)
        spread = sqrt(max(self.cov[0, 0], self.cov[1, 1]))
        gate = min(3 * self.size, max(1.35 * self.size, 3 * spread))
        accelerating = self._accelerating_center(t) if recovery else None
        lateral_limit = float("inf")
        if len(self.lateral_residuals) == self.lateral_residuals.maxlen:
            # A consistently clean flight can localize sideways displacement
            # more tightly than the generic position gate.
            lateral_limit = max(1.5, 4 * median(self.lateral_residuals))
        scores = []
        for ball in candidates:
            if not self._usable(ball):
                continue
            distance = min(
                dist(ball.center, prediction), dist(ball.center, extrapolated)
            )
            ratio = ball_size(ball) / self.size
            if not 0.5 <= ratio <= 2:
                continue
            # A sudden loss of area on one axis suggests partial occlusion.
            if ratio < 0.8 and ball.measurement == "elongated":
                continue
            if recovery:
                # An impact can reverse motion while the forward model is still
                # extrapolating. Search around the last measured center as well.
                reachable = min(
                    3 * self.size, 1.35 * self.size + speed * (t - self.last_seen)
                )
                distance = min(
                    distance, dist(ball.center, self.last_center) * gate / reachable
                )
                if accelerating is not None:
                    distance = min(distance, dist(ball.center, accelerating))
            elif normal is not None:
                expected = max(0.35 * self.size, 3 * sqrt(spread**2 + _variance(ball)))
                if distance > expected:
                    continue
                if abs((ball.center - prediction) @ normal) > lateral_limit:
                    continue
            if distance <= gate:
                score = (
                    distance / gate + 0.35 * abs(log(ratio)) - 0.15 * ball.confidence
                )
                scores.append((score, ball))

        scores.sort(key=lambda item: item[0])
        if not scores:
            return None
        cost, best = scores[0]
        # A score difference smaller than localization noise cannot support an
        # identity decision between two distinct, similarly plausible images.
        noise = sqrt(_variance(best))
        if any(
            score - cost <= noise / gate and dist(ball.center, best.center) > 2 * noise
            for score, ball in scores[1:]
        ):
            return None
        return best

    def _recover(self, ball, t):
        if ball is None:
            self.provisional = None
            return False
        previous, self.provisional = self.provisional, (ball, t)
        if previous is None:
            return False
        earlier, time = previous
        dt = t - time
        delta = np.asarray(ball.center) - earlier.center
        bound = 1.35 * self.size + np.linalg.norm(self.velocity) * dt
        if (
            np.linalg.norm(delta) > bound
            or not 0.5 <= ball_size(ball) / ball_size(earlier) <= 2
        ):
            return False
        variance = _variance(ball)
        if self._direction() is not None and np.linalg.norm(
            delta - self._observed_velocity() * dt
        ) < 2 * sqrt(variance):
            # A parallel offset alone does not establish a change of motion.
            self.provisional = previous
            return False
        self.state = np.array([*ball.center, *(delta / dt), 0.0, 0.0])
        self.cov = np.diag(
            [variance] * 2 + [2 * variance / dt**2] * 2 + [(100 * self.size) ** 2] * 2
        )
        self.cov[:2, 2:4] = self.cov[2:4, :2] = np.eye(2) * variance / dt
        self.size = ball_size(ball)
        self.last_center = ball.center
        self.last_seen = t
        self.provisional = None
        self.lateral_residuals.clear()
        self.recent_centers.clear()
        self.recent_centers.extend(((time, earlier.center), (t, ball.center)))
        return True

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
        if t is None or not isfinite(t) or (self.time is not None and t <= self.time):
            self.active = False
            self.time = None
            return TrackPoint(source="missing")
        previous, self.time = self.time, t
        if self.active:
            if t - self.last_seen > MAX_GAP_S + _TIME_EPSILON:
                self.active = False
            else:
                self._predict(t - previous)
        source = "full"
        if self.active:
            ball = self._choose(candidates, t)
            if self.hits < CONFIRM_COUNT and ball is None:
                self.active = False
                return self._acquire(candidates, t)
            local_candidates = []
            if (
                self.hits >= CONFIRM_COUNT
                and crop
                and (ball is None or ball.measurement == "elongated")
            ):
                self.crop_attempted = True
                local_candidates = crop(self._window())
                local = self._choose(local_candidates, t)
                if local and (not ball or local.measurement != "elongated"):
                    source, ball = "crop", local
            if ball is not None:
                self._correct(ball, t)
            else:
                ball = self._choose(candidates, t, recovery=True)
                if ball is None:
                    ball = self._choose(local_candidates, t, recovery=True)
                    source = "crop"
                if self._recover(ball, t):
                    return TrackPoint(
                        source=source, center=ball.center, observation=ball
                    )
                x, y = self.state[:2]
                if 0 <= x < self.width and 0 <= y < self.height:
                    return TrackPoint(source="predicted", center=(x, y))
                self.active = False
                return TrackPoint(source="missing")
        else:
            return self._acquire(candidates, t)
        # Keep evidence distinct from the filtered position used for association.
        return TrackPoint(source=source, center=ball.center, observation=ball)

    def _acquire(self, candidates, t):
        ball = max(
            (candidate for candidate in candidates if self._usable(candidate)),
            key=lambda b: b.confidence,
            default=None,
        )
        if ball is None:
            return TrackPoint(source="missing")
        self._start(ball, t)
        return TrackPoint(source="full", center=ball.center, observation=ball)

    @property
    def velocity(self):
        return self.state[2:4]
