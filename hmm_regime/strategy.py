"""Strategy, baselines, costs, and metrics — all on one causal convention.

EXECUTION-LAG CONVENTION (the backtest-side no-lookahead point). A weight w_t is decided
from information available at the close of day t (the filtered posterior at t, the 200-DMA
at t, etc.). It earns the NEXT day's return r_{t+1}. We work on the decision grid:
    pnl_t = w_t * r_next_t - cost_t,   where r_next_t = logret_{t+1}
            cost_t = |w_t - w_{t-1}| * cost_bps
So nothing computed from day t's close is ever multiplied by day t's own return. Every
strategy AND every baseline uses this identical convention, lag, and cost model, so the
bake-off is apples-to-apples.

The regime-conditioned strategy:  w_t = P(Bull) + neutral_w * P(Neutral) + 0 * P(Bear),
using the FILTERED posterior (the probability is what sizing uses). neutral_w is swept over
{0, 0.5, 1}; it is never argmax-selected.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


# ----------------------------- weight constructors -----------------------------

def hmm_target_weight(post: pd.DataFrame, neutral_w: float) -> pd.Series:
    """Continuous exposure from the filtered posterior. Long Bull, scaled Neutral, flat Bear."""
    w = post["Bull"] + neutral_w * post["Neutral"] + 0.0 * post["Bear"]
    return w.astype(float)


def buy_and_hold_weight(index: pd.Index) -> pd.Series:
    return pd.Series(1.0, index=index)


def vol_filter_weight(rv: pd.Series, median_window: int = 252) -> pd.Series:
    """Risk-off (flat) when realized vol exceeds its trailing rolling median, else long.
    The median is causal (right-aligned trailing window)."""
    med = rv.rolling(median_window, min_periods=median_window // 2).median()
    w = (rv <= med).astype(float)
    w[med.isna()] = 1.0  # before the median warms up, default invested
    return w


def trend_filter_weight(price: pd.Series, ma_window: int = 200) -> pd.Series:
    """Long only when price is above its trailing moving average (classic 200-DMA filter)."""
    ma = price.rolling(ma_window, min_periods=ma_window // 2).mean()
    w = (price > ma).astype(float)
    w[ma.isna()] = 1.0
    return w


# ----------------------------- deadband & backtest -----------------------------

def apply_deadband(w_target: pd.Series, band: float) -> pd.Series:
    """No-trade band: hold the current weight until the target moves by at least `band`.
    Continuous posterior exposure otherwise rebalances every day and compounds cost."""
    w = w_target.to_numpy(dtype=float)
    held = np.empty_like(w)
    cur = w[0]
    held[0] = cur
    for t in range(1, len(w)):
        if abs(w[t] - cur) >= band:
            cur = w[t]
        held[t] = cur
    return pd.Series(held, index=w_target.index)


def backtest(
    weights: pd.Series,
    logret: pd.Series,
    cost_bps: float,
    deadband: Optional[float] = None,
) -> pd.DataFrame:
    """Run one weight series through the lagged, cost-charged backtest.

    Returns a frame with columns: w (held weight at decision time t), turnover, cost,
    gross, net (all on the decision grid; the final row, which has no next-day return,
    is dropped).
    """
    w = weights.astype(float).copy()
    if deadband is not None:
        w = apply_deadband(w, deadband)
    w = w.reindex(logret.index).ffill().fillna(0.0)

    r_next = logret.shift(-1)  # return earned AFTER the decision at t
    turnover = w.diff().abs()
    turnover.iloc[0] = abs(w.iloc[0])  # cost of establishing the initial position
    cost = turnover * (cost_bps / 1e4)
    gross = w * r_next
    net = gross - cost

    df = pd.DataFrame({"w": w, "turnover": turnover, "cost": cost, "gross": gross, "net": net})
    return df.iloc[:-1]  # drop last row (no r_next)


# ----------------------------- metrics -----------------------------

def performance_metrics(bt: pd.DataFrame, ann: int = 252) -> Dict[str, float]:
    """CAGR, vol, Sharpe, Sortino, max drawdown, turnover, mean exposure — from net log pnl."""
    net = bt["net"].dropna()
    if len(net) == 0:
        return dict(CAGR=np.nan, Vol=np.nan, Sharpe=np.nan, Sortino=np.nan,
                    MaxDD=np.nan, Turnover=np.nan, MeanExposure=np.nan, N=0)
    mean_ann = net.mean() * ann
    vol_ann = net.std(ddof=0) * np.sqrt(ann)
    sharpe = mean_ann / vol_ann if vol_ann > 0 else np.nan
    downside = net[net < 0]
    dd_dev = downside.std(ddof=0) * np.sqrt(ann) if len(downside) > 1 else np.nan
    sortino = mean_ann / dd_dev if (np.isfinite(dd_dev) and dd_dev > 0) else np.nan

    n_years = len(net) / ann
    cagr = np.expm1(net.sum() / n_years) if n_years > 0 else np.nan  # net are log returns

    curve = np.exp(net.cumsum())
    peak = curve.cummax()
    max_dd = float((curve / peak - 1.0).min())

    turnover_ann = bt["turnover"].mean() * ann
    mean_exposure = bt["w"].mean()
    return dict(
        CAGR=float(cagr), Vol=float(vol_ann), Sharpe=float(sharpe),
        Sortino=float(sortino) if sortino is not None else np.nan,
        MaxDD=max_dd, Turnover=float(turnover_ann), MeanExposure=float(mean_exposure),
        N=int(len(net)),
    )


def regime_time_share(hard_label: pd.Series) -> Dict[str, float]:
    """% of OOS days spent in each canonical regime (a property of the HMM labeling)."""
    s = hard_label[hard_label != "warmup"]
    if len(s) == 0:
        return {}
    vc = s.value_counts(normalize=True)
    return {k: float(vc.get(k, 0.0)) for k in ("Bull", "Neutral", "Bear")}


# ----------------------------- vol-targeting (the extension) -----------------------------
# Exposure SIZING, not direction. Scale inversely to an expected-vol estimate to target a
# constant portfolio volatility. The only thing that differs across the contenders is HOW
# expected vol is estimated; the weight map, cost model, lag and cap are identical, so the
# bake-off isolates the value of the HMM's vol estimate over plain rolling_std.

def vol_target_weight(
    expvol_daily: pd.Series,
    target_annual_vol: float,
    leverage_cap: float = 1.0,
    ann: int = 252,
    floor: float = 0.0,
) -> pd.Series:
    """w_t = clip( target_daily_vol / expected_daily_vol_t , floor, leverage_cap ).

    expvol_daily must be CAUSAL (known at close t). Default cap 1.0 = no leverage.
    """
    target_daily = target_annual_vol / np.sqrt(ann)
    ev = expvol_daily.replace(0.0, np.nan)
    w = (target_daily / ev).clip(lower=floor, upper=leverage_cap)
    return w.fillna(0.0)


def realized_vol_daily(logret: pd.Series, window: int) -> pd.Series:
    """Trailing realized daily vol (causal). This is the expected-vol input for the plain
    RV-targeting baseline — the thing the HMM must beat."""
    return logret.rolling(window, min_periods=max(5, window // 2)).std(ddof=0)


def vix_expected_vol_daily(vix_close: pd.Series, ann: int = 252) -> pd.Series:
    """Convert the VIX (annualized vol in % points, known at close t) to an expected DAILY
    vol for vol-targeting."""
    return (vix_close.astype(float) / 100.0) / np.sqrt(ann)


def bear_long_weight(post: pd.DataFrame, scale: float = 1.0, cap: float = 1.0) -> pd.Series:
    """EXPERIMENTAL contrarian sizing: go long in proportion to filtered P(Bear). Sizes UP
    into high-vol/capitulation states. Dangerous in grinding bears — exploratory only."""
    return (post["Bear"].astype(float) * scale).clip(0.0, cap)


def vol_tracking_error(bt: pd.DataFrame, target_annual_vol: float, ann: int = 252) -> float:
    """Realized annualized vol of the strategy minus its target (how well it hit the target)."""
    net = bt["net"].dropna()
    if len(net) == 0:
        return np.nan
    return float(net.std(ddof=0) * np.sqrt(ann) - target_annual_vol)
