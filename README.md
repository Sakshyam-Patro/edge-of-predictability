# Edge of Predictability

**How far can modern ML forecast real-world chaos — and does the Lyapunov exponent predict where it fails?**

Foundation models like TimesFM and Chronos forecast time series impressively. But deterministic chaos imposes a hard limit: tiny errors blow up exponentially, so *point* prediction is impossible past a few "Lyapunov times" no matter how big the model. This project turns that limit into a benchmark.

We:

1. take **real-world chaotic signals** (ecology, solar, physiology, hydrology),
2. **prove they're actually chaotic** — surrogate-data tests + a largest-Lyapunov-exponent estimate from the raw signal,
3. **benchmark** time-series foundation models against from-scratch reservoir computing and strong baselines (including the "context parroting" baseline that's tough to beat on chaos), and
4. show that forecast skill **decomposes** into an easy structured part (trend/seasonality the big models nail zero-shot) and a hard **chaotic residual** governed by the Lyapunov horizon — where a 150-line model can match a billion-parameter one.

> A synthetic calibration rig (Lorenz, Rössler) is used **only** to prove the measurement code recovers known answers before we trust it on messy real data.

## Status

Early. The de-risking vertical slice is built and runnable:

```bash
uv sync --extra dev
uv run python scripts/proof.py     # writes figures/proof.png
uv run pytest -q                    # fast sanity tests
```

`scripts/proof.py` demonstrates the whole thesis in miniature on Lorenz: it estimates λ₁ from a single scalar signal (recovering ≈0.906), trains a from-scratch NGRC that forecasts to the Lyapunov horizon, then runs it autonomously to *regenerate the attractor* — and confirms the Lyapunov exponent of the model's own output matches the truth.

## Layout

```
src/eop/
  systems.py     ground-truth chaotic systems (calibration rig)
  ngrc.py        Next-Generation Reservoir Computing, from scratch
  embedding.py   Takens delay embedding + lag/dimension selection
  lyapunov.py    largest-Lyapunov estimation from data (Rosenstein) + VPT metric
scripts/proof.py the vertical-slice proof
tests/           fast sanity tests
```

See [the project plan](../.claude/plans/now-based-on-my-piped-wolf.md) for the full 10-week roadmap.
