"""Feature construction — deliberately three features, each economically justified.

Why exactly three (and why not more):
  A 3-state, full-covariance Gaussian HMM with d features estimates 3 means (3d),
  3 covariances (3 * d(d+1)/2), a 3x3 transition matrix and a length-3 start vector.
  At d=3 that is ~35 parameters, fit per fold on a few hundred effectively-independent
  daily points. Each extra feature adds a full extra row/column to every state's
  covariance -> the parameter count grows ~quadratically, covariances drift toward
  singular, and EM starts fitting noise. That is exactly the overfitting / parameter
  drift the guardrails warn about. Three near-orthogonal axes already span the economic
  content of Bull / Neutral / Bear.

The three axes:
  0) logret  — 1-day log return of ADJUSTED close. The quantity we ultimately care about,
                and the PRIMARY axis of the canonical labeling (state means are sorted on
                it). Signed, instantaneous.
  1) rv      — realized volatility: rolling std of log returns over `rv_window` (~1 month).
                Volatility clustering / the leverage effect is the single most robust
                non-stationarity in equity returns; it is what separates calm bull drift
                from stressed bear tape. Unsigned, smoothed.
  2) trend   — log(MA_fast / MA_slow). A medium-horizon persistence/trend term. Regimes
                have momentum beyond what a 1-day return plus short vol capture; this lets
                the model distinguish "drifting up calmly" from "chopping" from
                "trending down". It also mirrors the 200-DMA trend baseline we must beat.

CAUSALITY: every feature at time t uses only prices up to and including t (diff, rolling
mean/std with right-aligned windows). No future bar enters any feature value. Per-fold
standardization (fit on in-fold train rows only) is handled in walkforward.py, NOT here —
features here are returned in raw, interpretable units.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_NAMES = ("logret", "rv", "trend")


def build_features(prices: pd.DataFrame, rv_window: int, ma_fast: int, ma_slow: int) -> pd.DataFrame:
    """Return a DataFrame of the three causal features, NaNs from warmup dropped."""
    px = prices["close"].astype(float)
    logret = np.log(px).diff()
    rv = logret.rolling(rv_window).std(ddof=0)
    ma_f = px.rolling(ma_fast).mean()
    ma_s = px.rolling(ma_slow).mean()
    trend = np.log(ma_f / ma_s)
    feats = pd.DataFrame(
        {"logret": logret, "rv": rv, "trend": trend}, index=px.index
    )
    feats = feats.dropna()
    return feats


def feature_collinearity(feats: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix of the features — used to confirm low collinearity
    between the trend term and the 1-day return (amendment #6)."""
    return feats.corr()
