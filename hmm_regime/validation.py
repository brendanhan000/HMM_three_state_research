"""The real deliverable: a skeptical harness that treats the HMM as guilty until proven useful.

Contains:
  - build_bakeoff: HMM (neutral sweep x deadband on/off) vs all 3 baselines, side by side,
    over a given evaluation window, with identical costs and execution lag.
  - characterize_states: is Neutral an economic regime or a transition/garbage bucket?
  - stability_sweep: re-run the whole walk-forward under different EM seed streams and
    measure residual label + metric instability AFTER best-of-N.
  - verdict: plain-language head-to-head; does NOT bury a null result.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import CANON, Config
from .strategy import (
    backtest,
    buy_and_hold_weight,
    hmm_target_weight,
    performance_metrics,
    regime_time_share,
    trend_filter_weight,
    vol_filter_weight,
)
from .walkforward import WalkForwardResult, run_walkforward


# ----------------------------- bake-off -----------------------------

def _eval(weights, logret, cfg, deadband=None) -> Dict[str, float]:
    bt = backtest(weights, logret, cfg.cost_bps, deadband=deadband)
    return performance_metrics(bt, cfg.ann)


def build_bakeoff(
    result: WalkForwardResult,
    logret: pd.Series,
    price: pd.Series,
    rv: pd.Series,
    cfg: Config,
    window: Tuple[pd.Timestamp, pd.Timestamp],
    label: str,
) -> pd.DataFrame:
    """Side-by-side metrics over [window]. Baselines are evaluated on the SAME dates as the
    HMM OOS labels so no strategy gets a date the others don't."""
    lo, hi = window
    post = result.posteriors
    mask = (post.index >= lo) & (post.index <= hi) & (post["hard"] >= 0)
    dates = post.index[mask]
    if len(dates) == 0:
        return pd.DataFrame()

    lr = logret.reindex(dates)
    rows: Dict[str, Dict[str, float]] = {}

    # HMM strategy: neutral weight sweep x {no deadband, deadband}
    for nw in cfg.neutral_weights:
        w = hmm_target_weight(post.loc[dates], nw)
        tag = f"HMM n={nw:g}"
        rows[tag] = _eval(w, lr, cfg, deadband=None)
        rows[f"{tag}+band"] = _eval(w, lr, cfg, deadband=cfg.deadband)

    # Baselines, identical cost/lag, evaluated on the same dates.
    rows["BuyHold"] = _eval(buy_and_hold_weight(dates), lr, cfg)
    rows["VolFilter"] = _eval(vol_filter_weight(rv).reindex(dates), lr, cfg)
    rows["Trend200"] = _eval(trend_filter_weight(price).reindex(dates), lr, cfg)

    tbl = pd.DataFrame(rows).T
    tbl = tbl[["CAGR", "Vol", "Sharpe", "Sortino", "MaxDD", "Turnover", "MeanExposure", "N"]]
    tbl.attrs["label"] = label
    tbl.attrs["regime_share"] = regime_time_share(post.loc[dates, "hard_label"])
    return tbl


# ----------------------------- neutral characterization -----------------------------

def _avg_dwell(hard_label: pd.Series, name: str) -> float:
    """Average length of consecutive runs of regime `name` (realized persistence)."""
    runs: List[int] = []
    cur = 0
    for v in hard_label:
        if v == name:
            cur += 1
        elif cur > 0:
            runs.append(cur)
            cur = 0
    if cur > 0:
        runs.append(cur)
    return float(np.mean(runs)) if runs else 0.0


def characterize_states(
    result: WalkForwardResult, logret: pd.Series, cfg: Config
) -> pd.DataFrame:
    """Per canonical state: %days, realized avg dwell, and forward 1/5/21-day log-return
    distribution. Used to decide whether Neutral is economic or a transition bucket."""
    post = result.posteriors
    mask = post["hard"] >= 0
    dates = post.index[mask]
    hard = post.loc[dates, "hard_label"]

    cum = logret.cumsum()
    fwd = {}
    for k in (1, 5, 21):
        fwd[k] = (cum.shift(-k) - cum).reindex(dates)  # forward k-day log return at t

    rows = {}
    for name in CANON:
        sel = hard == name
        ndays = int(sel.sum())
        share = ndays / len(hard) if len(hard) else 0.0
        row = {"%days": 100 * share, "dwell": _avg_dwell(hard, name), "Ndays": ndays}
        for k in (1, 5, 21):
            x = fwd[k][sel].dropna()
            row[f"fwd{k}_mean_bp"] = 1e4 * x.mean() if len(x) else np.nan
            row[f"fwd{k}_std_bp"] = 1e4 * x.std(ddof=0) if len(x) else np.nan
            row[f"fwd{k}_hit%"] = 100 * (x > 0).mean() if len(x) else np.nan
        rows[name] = row
    tbl = pd.DataFrame(rows).T

    # Flag Neutral as a transition bucket: near-zero forward mean AND short dwell.
    neut = tbl.loc["Neutral"]
    median_dwell = tbl["dwell"].median()
    is_transition = (
        abs(neut["fwd21_mean_bp"]) < 0.25 * tbl["fwd21_mean_bp"].abs().max()
        and neut["dwell"] <= max(3.0, 0.6 * median_dwell)
    )
    tbl.attrs["neutral_is_transition"] = bool(is_transition)
    return tbl


# ----------------------------- stability sweep -----------------------------

def stability_sweep(
    feats: pd.DataFrame,
    logret: pd.Series,
    cfg: Config,
    window: Tuple[pd.Timestamp, pd.Timestamp],
    reference: WalkForwardResult,
) -> Dict[str, object]:
    """Re-run the entire walk-forward under each seed offset and measure residual
    instability AFTER best-of-N: (a) fraction of OOS days whose hard label differs from the
    reference run, (b) spread of the headline-strategy Sharpe across seeds."""
    lo, hi = window
    ref_post = reference.posteriors
    ref_mask = (ref_post.index >= lo) & (ref_post.index <= hi) & (ref_post["hard"] >= 0)
    ref_labels = ref_post.loc[ref_mask, "hard_label"]
    dates = ref_labels.index

    disagreement = []
    sharpes = []
    for s in cfg.stability_seeds:
        res = run_walkforward(feats, cfg, seed_offset=s)
        lab = res.posteriors.reindex(dates)["hard_label"]
        disagreement.append(float((lab.values != ref_labels.values).mean()))
        w = hmm_target_weight(res.posteriors.loc[dates], cfg.headline_neutral)
        m = performance_metrics(backtest(w, logret.reindex(dates), cfg.cost_bps, deadband=cfg.deadband), cfg.ann)
        sharpes.append(m["Sharpe"])

    sharpes = np.array(sharpes, dtype=float)
    max_disagree = float(np.nanmax(disagreement)) if disagreement else np.nan
    sharpe_range = float(np.nanmax(sharpes) - np.nanmin(sharpes)) if len(sharpes) else np.nan
    low_conf = (max_disagree > 0.10) or (sharpe_range > 0.5)
    return {
        "seeds": list(cfg.stability_seeds),
        "label_disagreement": disagreement,
        "max_disagreement": max_disagree,
        "sharpes": sharpes.tolist(),
        "sharpe_range": sharpe_range,
        "low_confidence": bool(low_conf),
    }


# ----------------------------- verdict -----------------------------

def verdict(
    bakeoff: pd.DataFrame, cfg: Config, neutral_is_transition: bool, low_confidence: bool
) -> str:
    """Plain-language head-to-head on the evaluation window. Does not bury the null."""
    if bakeoff.empty:
        return "No evaluation data in window; no verdict."

    headline = f"HMM n={cfg.headline_neutral:g}+band"
    if headline not in bakeoff.index:
        headline = f"HMM n={cfg.headline_neutral:g}"
    baselines = ["BuyHold", "VolFilter", "Trend200"]
    hmm_sharpe = bakeoff.loc[headline, "Sharpe"]
    best_base = bakeoff.loc[baselines, "Sharpe"].idxmax()
    base_sharpe = bakeoff.loc[best_base, "Sharpe"]
    d_sharpe = hmm_sharpe - base_sharpe

    hmm_dd = bakeoff.loc[headline, "MaxDD"]
    base_dd = bakeoff.loc[best_base, "MaxDD"]

    lines = []
    lines.append(f"Headline strategy: {headline}")
    lines.append(
        f"  Sharpe {hmm_sharpe:.2f} vs best baseline {best_base} {base_sharpe:.2f} "
        f"(delta {d_sharpe:+.2f})"
    )
    lines.append(f"  MaxDD {hmm_dd:.1%} vs {best_base} {base_dd:.1%}")

    beats = (d_sharpe > 0.0) and np.isfinite(d_sharpe)
    if beats and d_sharpe >= 0.20:
        msg = (f"VERDICT: the HMM strategy BEATS the best baseline ({best_base}) on Sharpe "
               f"by {d_sharpe:+.2f} after costs.")
    elif beats:
        msg = (f"VERDICT: the HMM strategy edges {best_base} by only {d_sharpe:+.2f} Sharpe "
               f"after costs — within noise; not a convincing win.")
    else:
        msg = (f"VERDICT: the HMM strategy does NOT beat {best_base} after costs "
               f"(delta {d_sharpe:+.2f} Sharpe). On this evidence, do not trade it as-is.")
    lines.append(msg)

    caveats = []
    if low_confidence:
        caveats.append("seed instability is HIGH after best-of-N (LOW CONFIDENCE)")
    if neutral_is_transition:
        caveats.append("Neutral behaves like a transition bucket — discount Neutral-mapped exposure")
    if caveats:
        lines.append("CAVEATS: " + "; ".join(caveats) + ".")
    if beats and (low_confidence or d_sharpe < 0.20):
        lines.append("On balance the edge is too fragile to rely on; prefer the simpler baseline.")
    return "\n".join(lines)
