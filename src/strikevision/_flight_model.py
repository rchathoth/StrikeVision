"""Internal motion, sphere projection and collision model in goal coordinates."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from .calibration.joint import _project

_GRAVITY = 9.81


@dataclass
class Scene:
    origin: np.ndarray
    radius: float
    corners: np.ndarray
    camera: np.ndarray
    axes: np.ndarray
    focal: np.ndarray
    principal: np.ndarray
    k1: float
    camera_noise: np.ndarray | None = None

    def project(self, positions, delta=None):
        # Perturbations for calibration sensitivity: camera translation and
        # rotation, fractional focal length, k1 and ground origin in X,Z.
        if delta is None:
            delta = np.zeros(10)
        world = np.vstack((self.corners, positions + [delta[8], 0, delta[9]]))
        axes = self.axes
        if np.any(delta[3:6]):
            flip = [1, -1, 1]
            rotvec = Rotation.from_matrix(axes * flip).as_rotvec()
            axes = Rotation.from_rotvec(rotvec + delta[3:6]).as_matrix() * flip
        camera = (world - self.camera - delta[:3]) @ axes.T
        pixels, sizes = _project(
            camera,
            self.focal * (1 + delta[6]),
            self.principal,
            self.k1 + delta[7],
            self.radius,
        )
        return pixels, sizes, camera[4:]


def integrate(initial, times, drag, turn, ground, time_scale=1.0):
    """Integrate one or many paths with quadratic drag and a horizontal turn."""
    gravity = 0 if ground else _GRAVITY

    def rhs(_, state):
        x, y, z = state.reshape(initial.shape)[3:]
        resistance = drag * np.sqrt(x * x + y * y + z * z)
        derivative = np.array(
            [
                x,
                y,
                z,
                turn * z - resistance * x,
                -gravity - resistance * y,
                -turn * x - resistance * z,
            ]
        )
        return (derivative * time_scale).ravel()

    if len(times) == 1 and times[0] == 0:
        return initial[None]
    result = solve_ivp(
        rhs, (0, times[-1]), initial.ravel(), t_eval=times, rtol=1e-7, atol=1e-8
    )
    if not result.success:
        raise ValueError("integration failed")
    return result.y.T.reshape(-1, *initial.shape)


@dataclass(frozen=True)
class Change:
    """Location of one impulse in the parameter vector, after launch."""

    start: int
    pitch: bool
    ground: bool

    @property
    def time_index(self):
        return self.start + (2 if self.pitch or self.ground else 3)

    def apply(self, state, parameters, radius):
        values = parameters[self.start : self.time_index]
        if self.pitch:
            retention, restitution = values
            state[1] = radius
            state[3:] *= np.array([retention, -restitution, retention])
        elif self.ground:
            state[[3, 5]] = values
        else:
            state[3:] = values


def piecewise(parameters, times, origin, ground, changes):
    """Integrate each supported arc. An impact can move across frame boundaries."""
    initial = np.array(
        [*origin, parameters[0], 0 if ground else parameters[5], parameters[1]]
    )
    drag, turn, offset = parameters[2:5]
    segments, contacts = [initial[None, :]], []
    first = 0
    for change in changes:
        hit = parameters[change.time_index]
        split = np.searchsorted(times, hit)
        interval = np.r_[times[first:split], hit] - offset
        incoming = integrate(initial, interval, drag, turn, ground)
        segments.append(incoming[:-1])
        contacts.append(incoming[-1])
        initial = incoming[-1].copy()
        change.apply(initial, parameters, origin[1])
        first, offset = split, hit
    segments.append(integrate(initial, times[first:] - offset, drag, turn, ground))
    return np.vstack(segments), np.asarray(contacts)


def weighted(rows, pixels, sizes):
    sized = rows[:, 3] > 0
    return np.r_[
        ((pixels - rows[:, 1:3]) / rows[:, 4:5]).ravel(),
        ((sizes - rows[:, 3]) / rows[:, 5])[sized],
    ]
