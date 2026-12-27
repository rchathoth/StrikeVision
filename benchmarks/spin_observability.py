"""Synthetic identifiability experiment. No video or production metrics.

Use a right-handed laboratory frame and a constant angular velocity. All
aerodynamic coefficients here are illustrative, with no field validation.
"""

import json

import numpy as np
from scipy.integrate import solve_ivp

GRAVITY = np.array([0, -9.81, 0])
RPM_TO_RAD_S = 2 * np.pi / 60


def infer(velocity, acceleration, *, magnus, drag_per_m=None):
    """Invert a = g - drag |v|v + magnus (omega x v) for synthetic vectors."""
    if not np.isfinite(magnus) or magnus <= 0:
        raise ValueError("A positive synthetic Magnus coefficient is required")
    v, a = np.asarray(velocity), np.asarray(acceleration)
    if v.ndim != 2 or v.shape[1] != 3 or a.shape != v.shape or not len(v):
        raise ValueError("Expected paired 3D vectors")
    # Each velocity loses the spin component parallel to it. Stacking
    # non-parallel directions can restore rank under the constant-spin model.
    design = magnus * np.cross(np.eye(3), v[:, None, :]).transpose(0, 2, 1)
    design = design.reshape(-1, 3)
    drag = -v * np.linalg.norm(v, axis=1, keepdims=True)
    target = a - GRAVITY
    singular = np.linalg.svd(design, compute_uv=False)
    if singular[-1] <= 1e-12 * singular[0]:
        return {"reason": "rank_deficient"}
    condition = float(singular[0] / singular[-1])
    if condition > 100:  # Illustrative refusal threshold for this experiment.
        return {"reason": "ill_conditioned", "condition": condition}
    # Isotropic drag is orthogonal to every column in the Magnus design.
    if drag_per_m is None:
        drag_per_m = (target * drag).sum() / (drag**2).sum()
    rhs = (target - drag_per_m * drag).ravel()
    omega = np.linalg.lstsq(design, rhs, rcond=None)[0]
    speed = np.linalg.norm(omega)
    return {
        "rpm": float(speed / RPM_TO_RAD_S),
        "axis": (omega / speed).tolist() if speed > 1e-10 else None,
        "drag_per_m": float(drag_per_m),
        "condition": condition,
        "residual_rms_mps2": float(np.sqrt(np.mean((design @ omega - rhs) ** 2))),
    }


def experiment():
    axis = np.array([0.48, 0.8, 0.36])
    rpm, magnus, drag = 600, 0.004, 0.013
    omega = rpm * RPM_TO_RAD_S * axis

    def acceleration(_, velocity):
        return (
            GRAVITY
            - drag * np.linalg.norm(velocity) * velocity
            + magnus * np.cross(omega, velocity)
        )

    times = np.arange(85) / 120
    v = solve_ivp(acceleration, (0, times[-1]), [1, 7, 24], t_eval=times).y.T
    a = np.array([acceleration(t, u) for t, u in zip(times, v, strict=True)])
    rng = np.random.default_rng(192)
    errors = []
    for _ in range(256):
        noisy = infer(
            v + rng.normal(0, 0.1, v.shape),
            a + rng.normal(0, 1, a.shape),
            magnus=magnus,
        )
        errors.append(abs(noisy["rpm"] - rpm))
    return {
        "synthetic_truth": {
            "rpm": rpm,
            "axis": axis.tolist(),
            "magnus": magnus,
            "drag_per_m": drag,
        },
        "known_drag": infer(v, a, magnus=magnus, drag_per_m=drag),
        "unknown_drag": infer(v, a, magnus=magnus),
        "twice_drag": infer(v, a, magnus=magnus, drag_per_m=2 * drag),
        "twice_magnus": infer(v, a, magnus=2 * magnus),
        "single_direction": infer(v[:1], a[:1], magnus=magnus),
        "short_arc": infer(v[:3], a[:3], magnus=magnus),
        "noise": {
            "trials": len(errors),
            "velocity_std_mps": 0.1,
            "acceleration_std_mps2": 1,
            "absolute_rpm_error_p50_p95": np.percentile(errors, [50, 95]).tolist(),
        },
        "release_spin": "Withheld. Unknown lift scale confounds RPM, short arcs "
        "leave the spin axis weakly constrained, and field validation is missing.",
    }


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2, allow_nan=False))
