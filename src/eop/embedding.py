"""Takens delay embedding and its two hyperparameters.

Real-world data usually gives you a *single* measured scalar x(t), not the full
state. Takens' theorem says you can reconstruct a diffeomorphic copy of the
attractor from delay vectors

    v(t) = [x(t), x(t-tau), x(t-2 tau), ..., x(t-(m-1) tau)]

provided the embedding dimension m is large enough and the lag tau is sensible.
We pick tau from the first minimum of the average mutual information, and m from
the false-nearest-neighbours criterion (Kennel et al. 1992).
"""

from __future__ import annotations

import numpy as np


def delay_embed(x: np.ndarray, m: int, tau: int) -> np.ndarray:
    """Return the (N, m) matrix of delay vectors for scalar series `x`."""
    x = np.asarray(x, float).ravel()
    n = len(x) - (m - 1) * tau
    if n <= 0:
        raise ValueError("series too short for the requested m, tau")
    return np.column_stack([x[i * tau : i * tau + n] for i in range(m)])


def mutual_information_lag(x: np.ndarray, max_lag: int = 50, bins: int = 64) -> int:
    """Choose tau as the first local minimum of average mutual information I(tau).

    I(tau) measures shared information between x(t) and x(t+tau); its first dip is
    the smallest lag at which the delayed coordinate adds genuinely new info.
    """
    x = np.asarray(x, float).ravel()
    ami = np.empty(max_lag + 1)
    for lag in range(max_lag + 1):
        a, b = x[: len(x) - lag], x[lag:]
        c_ab, _, _ = np.histogram2d(a, b, bins=bins)
        p_ab = c_ab / c_ab.sum()
        p_a = p_ab.sum(axis=1)
        p_b = p_ab.sum(axis=0)
        nz = p_ab > 0
        outer = p_a[:, None] * p_b[None, :]
        ami[lag] = np.sum(p_ab[nz] * np.log(p_ab[nz] / outer[nz]))
    # first lag where AMI stops decreasing
    for lag in range(1, max_lag):
        if ami[lag] < ami[lag - 1] and ami[lag] <= ami[lag + 1]:
            return lag
    return int(np.argmin(ami[1:]) + 1)


def false_nearest_neighbours(
    x: np.ndarray, tau: int, max_m: int = 10, rtol: float = 15.0, threshold: float = 0.01
) -> int:
    """Smallest embedding dimension at which the fraction of false neighbours
    drops below `threshold`. False neighbours are points that sit close only
    because the embedding is too low-dimensional and unfolds them apart at m+1."""
    x = np.asarray(x, float).ravel()
    for m in range(1, max_m + 1):
        emb = delay_embed(x, m, tau)
        emb_next = delay_embed(x, m + 1, tau)
        n = len(emb_next)
        emb = emb[:n]
        false = 0
        for i in range(n):
            d = np.linalg.norm(emb - emb[i], axis=1)
            d[i] = np.inf
            j = int(np.argmin(d))
            denom = d[j] if d[j] > 0 else 1e-12
            extra = abs(emb_next[i, -1] - emb_next[j, -1])
            if extra / denom > rtol:
                false += 1
        if false / n < threshold:
            return m
    return max_m
