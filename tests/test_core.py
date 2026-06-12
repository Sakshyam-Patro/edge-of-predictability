"""Fast sanity tests for the core forecasting + measurement primitives."""

from __future__ import annotations

import numpy as np

from eop import systems
from eop.chaos import is_chaotic
from eop.lyapunov import rosenstein, valid_prediction_time
from eop.ngrc import NGRC


def test_lorenz_shape_and_finiteness():
    traj = systems.lorenz(n_steps=500, transient=100)
    assert traj.states.shape == (500, 3)
    assert np.all(np.isfinite(traj.states))


def test_ngrc_fits_and_forecasts():
    traj = systems.lorenz(n_steps=3000, transient=500)
    model = NGRC(k=2, s=1, degree=2).fit(traj.states[:2500])
    pred = model.forecast(traj.states[2500 - model.warmup - 1 : 2500], horizon=50)
    assert pred.shape == (50, 3)
    assert np.all(np.isfinite(pred))
    # one-step prediction should be very accurate
    one_step_err = np.linalg.norm(pred[0] - traj.states[2500])
    assert one_step_err < 1.0


def test_rosenstein_recovers_positive_exponent():
    traj = systems.lorenz(n_steps=2500, transient=500)
    res = rosenstein(traj.states[:, 0], dt=traj.dt, m=3, tau=4, max_steps=120)
    # Lorenz is chaotic: estimate should be clearly positive and roughly ~0.9.
    assert 0.3 < res.lyap < 1.6


def test_vpt_is_finite_and_normalized():
    traj = systems.lorenz(n_steps=3000, transient=500)
    model = NGRC().fit(traj.states[:2500])
    pred = model.forecast(traj.states[2500 - model.warmup - 1 : 2500], horizon=200)
    vpt = valid_prediction_time(traj.states[2500:2700], pred, dt=traj.dt, lyap=traj.lyap_true)
    assert vpt["vpt_steps"] > 0
    assert np.isfinite(vpt["vpt_lyap_times"])


def test_chaos_gate_accepts_lorenz():
    traj = systems.lorenz(n_steps=2500, transient=1000)
    x = traj.states[:1000, 0]
    lam = rosenstein(x, dt=traj.dt, m=3, tau=6, max_steps=120).lyap
    verdict = is_chaotic(x, m=3, tau=6, n_surrogates=19, lyap=lam)
    assert verdict.is_chaotic
    assert verdict.k01 > 0.5          # 0-1 test sees chaos
    assert verdict.rank_p <= 0.05     # surrogate test sees nonlinearity


def test_chaos_gate_rejects_noise():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1000)
    verdict = is_chaotic(x, m=3, tau=3, n_surrogates=19)
    assert not verdict.is_chaotic     # fails the nonlinearity gate despite K01~1


def test_chaos_gate_rejects_limit_cycle():
    t = np.arange(1000) * 0.05
    cycle = np.sin(t) + 0.3 * np.sin(2 * t)   # periodic, nonlinear, NOT chaotic
    verdict = is_chaotic(cycle, m=3, tau=6, n_surrogates=19)
    assert not verdict.is_chaotic     # nonlinear but 0-1 test sees regular dynamics
