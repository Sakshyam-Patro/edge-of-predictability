"""Vertical-slice proof for 'Edge of Predictability'.

Goal: de-risk the whole project in one script. We show, on Lorenz (where the
answer is known), that:

  1. We can estimate the largest Lyapunov exponent FROM A SCALAR SIGNAL x(t)
     and recover the textbook value (~0.906).
  2. A from-scratch NGRC, trained only on one-step increments, forecasts the
     true trajectory out to a few Lyapunov times before chaos wins (VPT).
  3. Run autonomously, the same NGRC REGENERATES the Lorenz attractor, and the
     Lyapunov exponent estimated from *its* output matches the truth — i.e. it
     learned the dynamics, not just a short-horizon fit.

If this holds, the same measurement rig transfers to real-world data.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eop import systems
from eop.embedding import false_nearest_neighbours, mutual_information_lag
from eop.lyapunov import rosenstein, valid_prediction_time
from eop.ngrc import NGRC

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"


def main() -> None:
    rng = np.random.default_rng(0)  # noqa: F841  (kept for future stochastic baselines)

    # --- 1. ground-truth system -------------------------------------------------
    traj = systems.lorenz(dt=0.025, n_steps=25_000, transient=2_000)
    dt = traj.dt
    x_full = traj.states                     # (T, 3) full state
    x_scalar = traj.states[:, 0]             # what a single sensor would see
    print(f"system: {traj.name}  dt={dt}  true lambda_1={traj.lyap_true}  "
          f"Lyapunov time={traj.lyap_time:.3f}")

    # --- 2. embedding hyper-parameters from the scalar signal -------------------
    sub = x_scalar[:3000]
    tau = mutual_information_lag(sub, max_lag=40)
    m = false_nearest_neighbours(sub[:1500], tau=tau, max_m=8)
    print(f"embedding from scalar x(t):  tau={tau} samples  m={m}")

    # --- 3. lambda_1 estimated from the TRUE scalar signal ----------------------
    lyap_true = rosenstein(x_scalar[:3000], dt=dt, m=max(m, 3), tau=tau, max_steps=180)
    print(f"lambda_1 from TRUE x(t):     {lyap_true.lyap:.4f}  "
          f"(reference {traj.lyap_true})")

    # --- 4. train NGRC on one-step increments of the full state ----------------
    n_train = 20_000
    model = NGRC(k=2, s=1, degree=2, ridge=2.5e-6).fit(x_full[:n_train])
    n_features = model.W_out.shape[1]
    print(f"NGRC trained: k={model.k} degree={model.degree} -> {n_features} features")

    # --- 5. forecast skill: valid prediction time -------------------------------
    horizon = 800
    seed = x_full[n_train - model.warmup - 1 : n_train]
    pred = model.forecast(seed, horizon)
    truth_future = x_full[n_train : n_train + horizon]
    vpt = valid_prediction_time(truth_future, pred, dt=dt, lyap=traj.lyap_true)
    print(f"valid prediction time:       {vpt['vpt_time']:.2f} t.u. = "
          f"{vpt['vpt_lyap_times']:.2f} Lyapunov times")

    # --- 6. autonomous attractor regeneration + lambda_1 of the OUTPUT ---------
    gen = model.predict_autonomous(x_full[:model.warmup + 1], n_steps=8_000)
    lyap_gen = rosenstein(gen[2000:5000, 0], dt=dt, m=max(m, 3), tau=tau, max_steps=180)
    print(f"lambda_1 from NGRC output:   {lyap_gen.lyap:.4f}  "
          f"(should match {traj.lyap_true})")

    # --- 7. figure --------------------------------------------------------------
    FIG_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Edge of Predictability — vertical-slice proof (Lorenz)", fontsize=14)

    ax[0, 0].plot(x_full[:6000, 0], x_full[:6000, 2], lw=0.4, color="#1f77b4")
    ax[0, 0].set(title="True attractor", xlabel="x", ylabel="z")

    ax[0, 1].plot(gen[:6000, 0], gen[:6000, 2], lw=0.4, color="#d62728")
    ax[0, 1].set(title="NGRC autonomous reconstruction", xlabel="x", ylabel="z")

    tt = np.arange(horizon) * dt
    ax[1, 0].plot(tt, truth_future[:, 0], color="#1f77b4", lw=1.2, label="truth")
    ax[1, 0].plot(tt, pred[:, 0], color="#d62728", lw=1.2, ls="--", label="NGRC")
    ax[1, 0].axvline(vpt["vpt_time"], color="k", ls=":", lw=1)
    ax[1, 0].text(vpt["vpt_time"], ax[1, 0].get_ylim()[1] * 0.85,
                  f"  {vpt['vpt_lyap_times']:.1f} λ-times", fontsize=9)
    ax[1, 0].set(title="Forecast vs truth diverge at the Lyapunov horizon", xlabel="time", ylabel="x")
    ax[1, 0].legend(loc="upper right")

    ax[1, 1].plot(lyap_true.times, lyap_true.divergence, color="#1f77b4", label="true signal")
    ax[1, 1].plot(lyap_gen.times, lyap_gen.divergence, color="#d62728", label="NGRC output")
    ax[1, 1].set(title=f"Rosenstein divergence  (λ₁ true={lyap_true.lyap:.3f}, "
                       f"NGRC={lyap_gen.lyap:.3f})", xlabel="time", ylabel="⟨ln divergence⟩")
    ax[1, 1].legend()

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = FIG_DIR / "proof.png"
    fig.savefig(out, dpi=130)
    print(f"\nsaved figure -> {out}")


if __name__ == "__main__":
    main()
