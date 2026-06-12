"""Next-Generation Reservoir Computing (NGRC), from scratch.

NGRC (Gauthier, Bollt, Griffith & Barbosa, *Nature Communications* 2021) replaces
a randomly-connected reservoir with a deterministic *nonlinear feature library*
built directly from the input and a few of its time delays. The only trainable
part is a linear readout fit by ridge regression. No backprop, no GPU.

The model learns the one-step *increment* of the state,

    u(t+dt) - u(t)  ≈  W_out · phi(t)

where phi(t) stacks a constant, k delayed copies of the state (the linear
features), and the unique polynomial monomials of those linear features (the
nonlinear features). Trained that way, it can be run **autonomously** — feed each
prediction back in — to generate the system's attractor indefinitely.

The single most consequential design choice here is the feature library: which
delays (k, spacing s) and which monomials (the polynomial `degree`) you include.
That is the knob that decides whether the model captures the true dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np


def _poly_feature_index_pairs(d_lin: int, degree: int) -> list[tuple[int, ...]]:
    """Index tuples for the unique polynomial monomials of order 2..`degree`
    over `d_lin` linear features. Order-2 over 6 features -> 21 unique products."""
    pairs: list[tuple[int, ...]] = []
    for order in range(2, degree + 1):
        pairs.extend(combinations_with_replacement(range(d_lin), order))
    return pairs


@dataclass
class NGRC:
    """Next-Generation Reservoir Computing forecaster.

    Parameters
    ----------
    k : number of (time-delayed) taps that form the linear part of the feature
        vector. k=2 means "current state and one delay back".
    s : spacing (in samples) between consecutive taps.
    degree : highest polynomial order in the nonlinear feature library.
    ridge : Tikhonov regularization strength for the readout.
    """

    k: int = 2
    s: int = 1
    degree: int = 2
    ridge: float = 1e-4   # interior of the stable plateau (standardized features)

    # learned at fit time
    W_out: np.ndarray | None = None
    _d_state: int | None = None
    _poly_pairs: list[tuple[int, ...]] | None = None
    _mu: np.ndarray | None = None       # per-channel mean (state standardization)
    _sigma: np.ndarray | None = None    # per-channel std

    @property
    def warmup(self) -> int:
        """Samples of history required before the first feature vector exists."""
        return (self.k - 1) * self.s

    def _features(self, lin: np.ndarray) -> np.ndarray:
        """Build the full feature vector phi from a linear-feature vector `lin`.

        Layout: [constant, linear features..., nonlinear monomials...].
        """
        nonlin = np.array([np.prod(lin[list(p)]) for p in self._poly_pairs])
        return np.concatenate(([1.0], lin, nonlin))

    def _linear_vector(self, history: np.ndarray, t: int) -> np.ndarray:
        """Stack the k delayed state vectors ending at index t into one flat vector."""
        taps = [history[t - j * self.s] for j in range(self.k)]
        return np.concatenate(taps)

    def fit(self, traj: np.ndarray) -> NGRC:
        """Fit the readout on a single trajectory of shape (T, D)."""
        traj = np.asarray(traj, float)
        T, D = traj.shape
        self._d_state = D
        d_lin = D * self.k
        self._poly_pairs = _poly_feature_index_pairs(d_lin, self.degree)

        # Standardize the state so polynomial features stay O(1) regardless of the
        # signal's units; this keeps the autonomous map stable and lets one ridge
        # value transfer across systems with very different scales.
        self._mu = traj.mean(axis=0)
        self._sigma = traj.std(axis=0) + 1e-12
        z = (traj - self._mu) / self._sigma

        # Build the feature matrix Phi and the increment targets Y.
        feats, targets = [], []
        for t in range(self.warmup, T - 1):
            lin = self._linear_vector(z, t)
            feats.append(self._features(lin))
            targets.append(z[t + 1] - z[t])   # learn the (normalized) increment
        Phi = np.asarray(feats)          # (N, F)
        Y = np.asarray(targets)          # (N, D)

        # Ridge regression: W_out = (Phi^T Phi + ridge I)^-1 Phi^T Y, solved as a
        # well-conditioned linear system rather than an explicit inverse.
        F = Phi.shape[1]
        A = Phi.T @ Phi + self.ridge * np.eye(F)
        B = Phi.T @ Y
        self.W_out = np.linalg.solve(A, B).T   # (D, F)
        return self

    def predict_autonomous(self, seed: np.ndarray, n_steps: int) -> np.ndarray:
        """Run the model closed-loop for `n_steps`, seeded by `seed` (>= warmup+1
        recent states, shape (>=warmup+1, D)). Returns the generated trajectory."""
        if self.W_out is None:
            raise RuntimeError("Call fit() before predict_autonomous().")
        seed = np.asarray(seed, float)
        z = (seed - self._mu) / self._sigma           # work in standardized space
        hist = list(z[-(self.warmup + 1):])
        out = []
        for _ in range(n_steps):
            buf = np.asarray(hist)
            lin = self._linear_vector(buf, len(buf) - 1)
            phi = self._features(lin)
            nxt = buf[-1] + self.W_out @ phi          # integrate the predicted increment
            out.append(nxt)
            hist.append(nxt)
            hist.pop(0)
        return np.asarray(out) * self._sigma + self._mu   # de-standardize

    def forecast(self, context: np.ndarray, horizon: int) -> np.ndarray:
        """Convenience alias: forecast `horizon` steps ahead from a context window."""
        return self.predict_autonomous(context, horizon)
