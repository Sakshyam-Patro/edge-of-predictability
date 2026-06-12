"""Ground-truth chaotic systems used to *calibrate* the measurement pipeline.

These are not the headline of the project (real-world data is). They exist so we
can verify that a Lyapunov estimate or a forecast-skill metric recovers a *known*
answer before we trust the same code on messy real data. Lorenz is the workhorse:
its largest Lyapunov exponent is ~0.9056 and its Lyapunov time ~1.1 time units.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class Trajectory:
    """A sampled trajectory of a dynamical system."""

    t: np.ndarray          # shape (T,)        sample times
    states: np.ndarray     # shape (T, D)      state vectors
    dt: float              # uniform sample spacing
    name: str
    lyap_true: float | None = None   # analytic/reference largest Lyapunov exponent

    @property
    def lyap_time(self) -> float | None:
        if self.lyap_true is None or self.lyap_true <= 0:
            return None
        return 1.0 / self.lyap_true


def _integrate(rhs, u0, dt, n_steps, transient, name, lyap_true) -> Trajectory:
    """Integrate `rhs` with a high-order adaptive solver, discard the transient,
    then resample onto a uniform grid of spacing `dt`."""
    total = n_steps + transient
    t_end = total * dt
    t_eval = np.arange(total) * dt
    sol = solve_ivp(
        rhs, (0.0, t_end), u0, t_eval=t_eval,
        method="DOP853", rtol=1e-10, atol=1e-12, dense_output=False,
    )
    states = sol.y.T[transient:]          # drop transient so we sit on the attractor
    t = sol.t[transient:] - sol.t[transient]
    return Trajectory(t=t, states=states, dt=dt, name=name, lyap_true=lyap_true)


def lorenz(
    dt: float = 0.025,
    n_steps: int = 10_000,
    transient: int = 2_000,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
    u0=(1.0, 1.0, 1.0),
) -> Trajectory:
    """Classic Lorenz '63 system in the chaotic regime (rho=28)."""

    def rhs(_t, u):
        x, y, z = u
        return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]

    return _integrate(
        rhs, np.asarray(u0, float), dt, n_steps, transient,
        name="lorenz", lyap_true=0.9056,
    )


def rossler(
    dt: float = 0.05,
    n_steps: int = 10_000,
    transient: int = 2_000,
    a: float = 0.2,
    b: float = 0.2,
    c: float = 5.7,
    u0=(0.0, 1.0, 1.0),
) -> Trajectory:
    """Rössler system in its standard chaotic regime (largest LE ~0.071)."""

    def rhs(_t, u):
        x, y, z = u
        return [-y - z, x + a * y, b + z * (x - c)]

    return _integrate(
        rhs, np.asarray(u0, float), dt, n_steps, transient,
        name="rossler", lyap_true=0.0714,
    )
