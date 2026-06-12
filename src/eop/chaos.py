"""Is a real-world signal *actually* chaotic, or just autocorrelated noise?

This is the credibility gate of the whole project: before we benchmark forecasts
"against the Lyapunov horizon" of a real dataset, we must show the dataset has
nonlinear deterministic structure at all. We use the surrogate-data method:

  * Generate IAAFT surrogates — randomized series that share the original's power
    spectrum AND amplitude distribution, but have any nonlinear structure
    destroyed. They embody the null hypothesis "this is just (possibly colored)
    linear noise."
  * Compute a statistic that is *sensitive to nonlinear determinism* on both the
    real data and the surrogate ensemble. Here: the error of a simple
    locally-constant (nearest-neighbour) predictor in delay-embedded space, which
    is LOW for deterministic dynamics and HIGH for noise.
  * If the real data's statistic sits far outside the surrogate cloud, reject the
    null: the signal has nonlinear structure consistent with chaos.

`is_chaotic` applies a two-gate decision grounded in standard practice:
nonlinearity (surrogate rank test, Theiler et al. 1992) AND chaos-vs-regular
(the Gottwald-Melbourne 0-1 test, plus an optional positive-Lyapunov check).
Both are necessary — the surrogate test can't tell chaos from a nonlinear limit
cycle, and the 0-1 test flags noise as chaotic too; only together do they
isolate deterministic chaos.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .embedding import delay_embed, mutual_information_lag


def iaaft_surrogates(
    x: np.ndarray, n_surrogates: int = 39, n_iter: int = 100, seed: int = 0
) -> np.ndarray:
    """Iterative Amplitude-Adjusted Fourier Transform surrogates (Schreiber &
    Schmitz 1996). Returns an (n_surrogates, len(x)) array.

    Each surrogate alternately (a) imposes the original power spectrum and
    (b) re-imposes the original amplitude distribution by rank-ordering, until
    both are matched. 39 surrogates supports a one-sided test at ~p=0.025.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float).ravel()
    n = len(x)
    sorted_x = np.sort(x)
    target_amp = np.abs(np.fft.rfft(x))

    surrogates = np.empty((n_surrogates, n))
    for s_idx in range(n_surrogates):
        s = rng.permutation(x)
        for _ in range(n_iter):
            phases = np.angle(np.fft.rfft(s))
            s = np.fft.irfft(target_amp * np.exp(1j * phases), n=n)  # impose spectrum
            ranks = np.argsort(np.argsort(s))
            s = sorted_x[ranks]                                       # impose distribution
        surrogates[s_idx] = s
    return surrogates


def nonlinear_prediction_error(
    x: np.ndarray,
    m: int = 3,
    tau: int = 1,
    n_neighbours: int = 4,
    theiler: int | None = None,
    horizon: int = 1,
) -> float:
    """Normalized error of a locally-constant predictor in delay space.

    For each delay vector we predict the value `horizon` steps after its most
    recent coordinate as the mean of its nearest neighbours' corresponding future
    values. Deterministic signals are predictable (low error); noise is not
    (error ~ 1). Cost is O(N^2) — keep N <= ~1000 for surrogate testing.
    """
    x = np.asarray(x, float).ravel()
    emb = delay_embed(x, m, tau)
    last_time = (m - 1) * tau
    target_idx = np.arange(len(emb)) + last_time + horizon
    keep = target_idx < len(x)
    emb, targets = emb[keep], x[target_idx[keep]]
    n = len(emb)
    if theiler is None:
        theiler = tau * m

    sq_err = np.empty(n)
    for i in range(n):
        d = np.linalg.norm(emb - emb[i], axis=1)
        lo, hi = max(0, i - theiler), min(n, i + theiler + 1)
        d[lo:hi] = np.inf
        nn = np.argpartition(d, n_neighbours)[:n_neighbours]
        sq_err[i] = (targets[nn].mean() - targets[i]) ** 2
    rmse = np.sqrt(sq_err.mean())
    return float(rmse / (np.std(targets) + 1e-12))


def zero_one_test(
    x: np.ndarray, subsample: int = 1, n_c: int = 100, seed: int = 0
) -> float:
    """0-1 test for chaos (Gottwald & Melbourne 2004; impl. per SIAM 2009).

    Returns K in [0, 1]: ~0 for regular (periodic/quasi-periodic) dynamics, ~1 for
    chaos. Works directly on the scalar series — no phase-space reconstruction.

    For each of `n_c` random frequencies c, we drive a 2-D system with the data,
    measure the (drift-corrected) mean-square displacement growth, and correlate
    it with time: linear (diffusive) growth => K~1, bounded growth => K~0. K is
    the median over the c's. Note the data must not be oversampled, so we
    `subsample` it first (pass roughly the autocorrelation/AMI lag).
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float).ravel()
    if subsample > 1:
        x = x[::subsample]
    n = len(x)
    n_cut = n // 10
    if n_cut < 10:
        raise ValueError("series too short for the 0-1 test after subsampling")
    js = np.arange(1, n + 1)
    mean_sq = x.mean() ** 2
    nn = np.arange(1, n_cut + 1)
    k_values = []
    for _ in range(n_c):
        c = rng.uniform(np.pi / 5, 4 * np.pi / 5)   # avoid resonant frequencies
        p = np.cumsum(x * np.cos(js * c))
        q = np.cumsum(x * np.sin(js * c))
        msd = np.array([np.mean((p[k:] - p[:-k]) ** 2 + (q[k:] - q[:-k]) ** 2)
                        for k in nn])
        drift = mean_sq * (1.0 - np.cos(nn * c)) / (1.0 - np.cos(c))
        d = msd - drift                              # remove deterministic drift
        k_values.append(np.corrcoef(nn, d)[0, 1])    # correlation with time
    return float(np.median(k_values))


@dataclass
class ChaosVerdict:
    is_chaotic: bool
    reason: str
    data_stat: float        # nonlinear prediction error of the data
    surrogate_mean: float
    surrogate_std: float
    z_score: float          # (surrogate_mean - data_stat) / surrogate_std
    rank_p: float           # distribution-free one-sided p-value from the rank test
    k01: float              # 0-1 test statistic (~1 chaotic, ~0 regular)
    lyap: float | None = None


def is_chaotic(
    x: np.ndarray,
    *,
    m: int = 3,
    tau: int | None = None,
    n_surrogates: int = 39,
    seed: int = 0,
    max_len: int = 2000,
    lyap: float | None = None,
    alpha: float = 0.05,
    k01_threshold: float = 0.5,
) -> ChaosVerdict:
    """Decide whether scalar series `x` is genuine deterministic chaos.

    Two gates, following standard nonlinear-time-series practice:

      Gate 1 — NONLINEARITY (rules out linear/colored noise). A surrogate-data
        test (Theiler et al. 1992): the data's locally-constant prediction error
        must be significantly *lower* than that of IAAFT surrogates. We use a
        distribution-free rank test — with K surrogates the smallest attainable
        one-sided p-value is 1/(K+1) — and require p <= `alpha`.

      Gate 2 — CHAOS vs. REGULAR (rules out periodic / quasi-periodic dynamics).
        The 0-1 test for chaos must indicate diffusive growth (k01 >= threshold),
        and if a largest-Lyapunov estimate `lyap` is supplied it must be positive.

    Both gates are necessary: the surrogate test alone can't tell chaos from a
    nonlinear limit cycle, and the 0-1 test alone flags noise as "chaotic" too.
    Only their conjunction isolates deterministic chaos.
    """
    x = np.asarray(x, float).ravel()
    if len(x) > max_len:
        x = x[:max_len]
    if tau is None:
        tau = mutual_information_lag(x)

    # Gate 1: surrogate-data nonlinearity test
    data_stat = nonlinear_prediction_error(x, m=m, tau=tau)
    surr = iaaft_surrogates(x, n_surrogates=n_surrogates, seed=seed)
    surr_stats = np.array([nonlinear_prediction_error(s, m=m, tau=tau) for s in surr])
    surr_mean, surr_std = float(surr_stats.mean()), float(surr_stats.std() + 1e-12)
    z = (surr_mean - data_stat) / surr_std
    # one-sided rank p-value: how often a surrogate predicts at least as well
    rank_p = (1 + int(np.sum(surr_stats <= data_stat))) / (n_surrogates + 1)
    nonlinear = rank_p <= alpha

    # Gate 2: chaos vs. regular dynamics
    k01 = zero_one_test(x, subsample=max(1, tau), seed=seed)
    lyap_ok = lyap is None or lyap > 0
    chaotic_dynamics = (k01 >= k01_threshold) and lyap_ok

    verdict = bool(nonlinear and chaotic_dynamics)
    if not nonlinear:
        reason = (f"indistinguishable from linear noise (rank p={rank_p:.3f} > {alpha}, "
                  f"z={z:.2f}) — fails the nonlinearity gate")
    elif not (k01 >= k01_threshold):
        reason = (f"nonlinear (p={rank_p:.3f}) but 0-1 test K={k01:.2f} < {k01_threshold} "
                  f"— looks regular (periodic/quasi-periodic), not chaotic")
    elif not lyap_ok:
        reason = (f"nonlinear & 0-1 K={k01:.2f}, but estimated lambda_1={lyap:.3f} <= 0 "
                  f"— not chaotic")
    else:
        reason = (f"deterministic chaos: nonlinear (p={rank_p:.3f}, z={z:.2f}) and "
                  f"0-1 test K={k01:.2f}" + (f", lambda_1={lyap:.3f}>0" if lyap is not None else ""))

    return ChaosVerdict(
        is_chaotic=verdict, reason=reason, data_stat=data_stat,
        surrogate_mean=surr_mean, surrogate_std=surr_std, z_score=z,
        rank_p=rank_p, k01=k01, lyap=lyap,
    )
