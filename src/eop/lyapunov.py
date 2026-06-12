"""Estimating the largest Lyapunov exponent *from data* (Rosenstein et al. 1993).

The largest Lyapunov exponent lambda_1 measures the average exponential rate at
which nearby trajectories diverge. lambda_1 > 0 is the operational signature of
chaos, and 1/lambda_1 (the "Lyapunov time") sets the horizon beyond which point
forecasting is fundamentally impossible. Crucially we estimate it from a *scalar
time series* — exactly what we get from real measurements — by:

  1. delay-embedding the series,
  2. for each point, finding its nearest neighbour (excluding temporally-close
     points via a Theiler window),
  3. tracking how the log-distance between each pair grows over time,
  4. reading lambda_1 off the slope of the linear region of <ln divergence>.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .embedding import delay_embed


@dataclass
class LyapunovResult:
    lyap: float                 # estimated largest Lyapunov exponent (per time unit)
    divergence: np.ndarray      # mean log-divergence curve <ln d(i)>
    times: np.ndarray           # time axis (in real units) for the curve
    fit_slice: slice            # window used for the linear fit


def rosenstein(
    x: np.ndarray,
    dt: float,
    m: int = 3,
    tau: int = 1,
    theiler: int | None = None,
    max_steps: int = 300,
    fit_frac: tuple[float, float] = (0.1, 0.5),
) -> LyapunovResult:
    """Rosenstein largest-Lyapunov estimate for scalar series `x`.

    `fit_frac` selects the fraction of the divergence curve used for the linear
    fit. The curve has three parts: a steep initial transient (neighbours are
    artificially close), a clean linear scaling region (slope = lambda_1), then
    saturation at the attractor diameter. We skip the transient and stop before
    saturation, fitting the middle stretch.
    """
    x = np.asarray(x, float).ravel()
    emb = delay_embed(x, m, tau)
    n = len(emb)
    if theiler is None:
        theiler = tau * m  # exclude temporally-correlated "neighbours"

    # nearest spatial neighbour of each point, respecting the Theiler window
    neighbour = np.empty(n, dtype=int)
    for i in range(n):
        d = np.linalg.norm(emb - emb[i], axis=1)
        lo, hi = max(0, i - theiler), min(n, i + theiler + 1)
        d[lo:hi] = np.inf
        neighbour[i] = int(np.argmin(d))

    # track divergence of each pair forward in time
    max_steps = min(max_steps, n - 1)
    log_div_sum = np.zeros(max_steps)
    counts = np.zeros(max_steps)
    for i in range(n):
        j = neighbour[i]
        max_k = min(max_steps, n - i, n - j)
        for k in range(max_k):
            dist = np.linalg.norm(emb[i + k] - emb[j + k])
            if dist > 0:
                log_div_sum[k] += np.log(dist)
                counts[k] += 1
    valid = counts > 0
    divergence = np.full(max_steps, np.nan)
    divergence[valid] = log_div_sum[valid] / counts[valid]

    times = np.arange(max_steps) * dt
    lo = int(fit_frac[0] * max_steps)
    hi = max(lo + 2, int(fit_frac[1] * max_steps))
    fit_slice = slice(lo, hi)
    sl = np.isfinite(divergence[fit_slice])
    tt = times[fit_slice][sl]
    dd = divergence[fit_slice][sl]
    slope = np.polyfit(tt, dd, 1)[0]
    return LyapunovResult(lyap=slope, divergence=divergence, times=times, fit_slice=fit_slice)


def valid_prediction_time(
    truth: np.ndarray,
    pred: np.ndarray,
    dt: float,
    lyap: float,
    threshold: float = 0.4,
) -> dict:
    """Forecast horizon until the normalized error first exceeds `threshold`.

    Error is normalized by the spread of the true trajectory, so it is unitless
    and comparable across systems. We report the horizon both in real time and in
    *Lyapunov times* (horizon * lambda_1) — the field-standard unit in which the
    predictability limit of different chaotic systems becomes comparable.
    """
    truth = np.asarray(truth, float)
    pred = np.asarray(pred, float)
    n = min(len(truth), len(pred))
    truth, pred = truth[:n], pred[:n]
    scale = np.sqrt(np.mean(np.var(truth, axis=0)))
    err = np.linalg.norm(truth - pred, axis=1) / (scale + 1e-12)
    over = np.where(err > threshold)[0]
    step = int(over[0]) if len(over) else n
    horizon = step * dt
    return {
        "vpt_steps": step,
        "vpt_time": horizon,
        "vpt_lyap_times": horizon * lyap if lyap > 0 else float("nan"),
        "error_curve": err,
    }
