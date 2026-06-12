"""Edge of Predictability — forecasting chaos at the Lyapunov horizon.

Core building blocks:
    systems   — generators for ground-truth chaotic systems (calibration rig)
    ngrc      — Next-Generation Reservoir Computing (from-scratch forecaster)
    embedding — Takens delay embedding + lag/dimension selection
    lyapunov  — largest-Lyapunov-exponent estimation *from data* (Rosenstein)
"""

from __future__ import annotations

__version__ = "0.1.0"
