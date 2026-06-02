"""Vol-sizing extension: is the regime posterior a useful VOLATILITY signal (exposure
sizing), and does it beat plain rolling-std vol-targeting? Same skeptical bar as before.

Design (see the restatement): HMM vol-targeting scales exposure inversely to a
posterior-weighted expected vol; it is bench-raced against plain RV-targeting (the one to
beat), VIX-targeting, buy&hold and the 200-DMA — out-of-sample, after costs, across MULTIPLE
non-overlapping windows that include drawdowns (2018Q4, 2020, 2022), with config selection
done only on an early dev block. HARD STOP: if HMM vol-targeting does not beat plain
RV-targeting across the drawdown windows, retire it to dashboard-flag duty.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import CANON, Config, candidate_grid
from .data import load_prices, load_vix, synthetic_prices
from .features import build_features, feature_collinearity
from .strategy import (
    backtest,
    bear_long_weight,
    buy_and_hold_weight,
    performance_metrics,
    realized_vol_daily,
    regime_time_share,
    trend_filter_weight,
    vix_expected_vol_daily,
    vol_target_weight,
)
from .walkforward import WalkForwardResult, run_walkforward


# ----------------------------- OOS windows (rolling-origin) -----------------------------

@dataclass(frozen=True)
class Window:
    name: str
    start: str
    end: str
    drawdown: bool  # contains a major equity drawdown -> drives the hard-stop verdict


def default_windows() -> List[Window]:
    """Non-overlapping later-period windows. Each drawdown=True window CONTAINS a real
    stress episode, so a single bull regime cannot flatter the aggregate."""
    return [
        Window("2016-17 calm", "2016-01-01", "2017-12-31", False),
        Window("2018-19 (Q4'18 selloff)", "2018-01-01", "2019-12-31", True),
        Window("2020-21 (COVID crash)", "2020-01-01", "2021-12-31", True),
        Window("2022-23 (2022 bear)", "2022-01-01", "2023-12-31", True),
        Window("2024-26 (bull)", "2024-01-01", "2100-01-01", False),
    ]


def _banner(t: str) -> None:
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


def _fmt(tbl: pd.DataFrame) -> str:
    show = tbl.copy()
    for c in ("CAGR", "Vol", "VolErr", "MaxDD", "MeanExposure"):
        if c in show:
            show[c] = show[c].map(lambda v: f"{v:6.1%}" if pd.notna(v) else "   nan")
    for c in ("Sharpe", "Sortino", "Turnover"):
        if c in show:
            show[c] = show[c].map(lambda v: f"{v:6.2f}" if pd.notna(v) else "   nan")
    if "N" in show:
        show["N"] = show["N"].map(lambda v: f"{int(v)}" if pd.notna(v) else "0")
    return show.to_string()


# ----------------------------- strategy construction -----------------------------

def build_strategy_frames(
    result: WalkForwardResult,
    logret: pd.Series,
    price: pd.Series,
    vix_daily_expvol: Optional[pd.Series],
    cfg: Config,
    oos_dates: pd.DatetimeIndex,
    target_vol: float,
    leverage_cap: float,
) -> Dict[str, pd.DataFrame]:
    """Backtest each contender ONCE over the full OOS index; per-window metrics are taken by
    slicing these frames (so there is no per-window boundary re-charging)."""
    post = result.posteriors.loc[oos_dates]
    lr = logret.reindex(oos_dates)

    frames: Dict[str, pd.DataFrame] = {}

    # (a) HMM-posterior vol-targeting
    hmm_ev = result.posteriors["hmm_expvol"].reindex(oos_dates)
    w_hmm = vol_target_weight(hmm_ev, target_vol, leverage_cap, cfg.ann)
    frames["HMM-volTgt"] = backtest(w_hmm, lr, cfg.cost_bps, deadband=cfg.deadband)

    # (b) plain realized-vol targeting -- the baseline to beat
    rv_ev = realized_vol_daily(logret, cfg.rv_window).reindex(oos_dates)
    w_rv = vol_target_weight(rv_ev, target_vol, leverage_cap, cfg.ann)
    frames["RV-volTgt"] = backtest(w_rv, lr, cfg.cost_bps, deadband=cfg.deadband)

    # (c) VIX-based vol targeting (if available)
    if vix_daily_expvol is not None:
        w_vix = vol_target_weight(vix_daily_expvol.reindex(oos_dates), target_vol, leverage_cap, cfg.ann)
        frames["VIX-volTgt"] = backtest(w_vix, lr, cfg.cost_bps, deadband=cfg.deadband)

    # (d) buy & hold, (e) 200-DMA trend filter
    frames["BuyHold"] = backtest(buy_and_hold_weight(oos_dates), lr, cfg.cost_bps)
    frames["Trend200"] = backtest(trend_filter_weight(price).reindex(oos_dates), lr, cfg.cost_bps)
    return frames


def metrics_table(frames: Dict[str, pd.DataFrame], dates: pd.DatetimeIndex, target_vol: float, ann: int) -> pd.DataFrame:
    rows = {}
    for name, bt in frames.items():
        sub = bt.loc[bt.index.intersection(dates)]
        m = performance_metrics(sub, ann)
        m["VolErr"] = (m["Vol"] - target_vol) if np.isfinite(m["Vol"]) else np.nan
        rows[name] = m
    tbl = pd.DataFrame(rows).T
    cols = ["CAGR", "Vol", "VolErr", "Sharpe", "Sortino", "MaxDD", "Turnover", "MeanExposure", "N"]
    return tbl[cols]


def _window_dates(oos_dates: pd.DatetimeIndex, w: Window) -> pd.DatetimeIndex:
    lo, hi = pd.Timestamp(w.start), pd.Timestamp(w.end)
    return oos_dates[(oos_dates >= lo) & (oos_dates <= hi)]


# ----------------------------- orchestration -----------------------------

def run_volsizing(
    cfg: Config,
    synthetic: bool,
    do_search: bool,
    outdir: str,
    target_vol: float,
    dev_end: str,
    leverage_cap: float,
    run_bear_long: bool,
) -> None:
    os.makedirs(outdir, exist_ok=True)
    dev_cut = pd.Timestamp(dev_end)

    # ---------- data ----------
    _banner("DATA (vol-sizing evaluation)")
    if synthetic:
        prices, _ = synthetic_prices(seed=7)
        vix = None
        print(f"Synthetic data {prices.index.min().date()}..{prices.index.max().date()} "
              "(offline; plumbing only). VIX unavailable -> VIX baseline skipped.")
    else:
        prices = load_prices(cfg.ticker, cfg.start, cfg.end)
        vix = load_vix(cfg.start, cfg.end)
        print(f"{cfg.ticker} {prices.index.min().date()}..{prices.index.max().date()}; "
              f"VIX {'loaded' if vix is not None else 'UNAVAILABLE (baseline skipped)'}.")
    print(f"Config SELECTION on dev block <= {dev_cut.date()} only; evaluation on later "
          f"non-overlapping windows (incl. drawdowns). Target vol {target_vol:.0%}, "
          f"leverage cap {leverage_cap:g}.")

    # ---------- PHASE 1: config selection on the dev block ----------
    _banner("PHASE 1 - CONFIG SELECTION on dev block (drawdown windows untouched)")
    print("Rule: highest dev-block HMM-volTgt Sharpe. RV-volTgt shown for context. "
          "Target vol fixed a priori, NOT tuned.\n")
    grid = candidate_grid(cfg) if do_search else [cfg]
    sel_rows = {}
    best_cfg, best_sharpe = None, -np.inf
    for i, c in enumerate(grid):
        feats_c = build_features(prices, c.rv_window, c.ma_fast, c.ma_slow)
        dev_feats = feats_c.loc[feats_c.index <= dev_cut]
        res = run_walkforward(dev_feats, c, seed_offset=0)
        oos = res.posteriors.index[res.posteriors["hard"] >= 0]
        if len(oos) < 50:
            continue
        frames = build_strategy_frames(res, feats_c["logret"], prices["close"], None, c, oos, target_vol, leverage_cap)
        tbl = metrics_table(frames, oos, target_vol, c.ann)
        tag = f"cov={c.covariance_type},ma={c.ma_fast}/{c.ma_slow}"
        sh_hmm = tbl.loc["HMM-volTgt", "Sharpe"]
        sel_rows[tag] = {"HMM_Sharpe": sh_hmm, "RV_Sharpe": tbl.loc["RV-volTgt", "Sharpe"],
                         "HMM-RV": sh_hmm - tbl.loc["RV-volTgt", "Sharpe"]}
        print(f"[{i+1}/{len(grid)}] {tag}: HMM-volTgt Sharpe {sh_hmm:.3f}, "
              f"RV-volTgt {tbl.loc['RV-volTgt','Sharpe']:.3f}")
        if np.isfinite(sh_hmm) and sh_hmm > best_sharpe:
            best_sharpe, best_cfg = sh_hmm, c
    assert best_cfg is not None, "No config produced a finite dev-block Sharpe."
    print("\nDev-block selection summary:")
    print(pd.DataFrame(sel_rows).T.to_string(float_format=lambda v: f"{v:7.3f}"))
    frozen = best_cfg
    print(f"\nFROZEN CONFIG: cov={frozen.covariance_type}, ma={frozen.ma_fast}/{frozen.ma_slow} "
          f"(dev HMM-volTgt Sharpe {best_sharpe:.3f}). Locked; drawdown windows were untouched.")

    # ---------- PHASE 2: frozen config, multi-window OOS bake-off ----------
    _banner("PHASE 2 - MULTI-WINDOW OOS BAKE-OFF (frozen config)")
    feats = build_features(prices, frozen.rv_window, frozen.ma_fast, frozen.ma_slow)
    logret = feats["logret"]
    result = run_walkforward(feats, frozen, seed_offset=0)
    all_oos = result.posteriors.index[result.posteriors["hard"] >= 0]
    oos_dates = all_oos[all_oos > dev_cut]  # evaluate strictly after the selection block

    vix_ev = None
    if vix is not None:
        vix_ev = vix_expected_vol_daily(vix).reindex(feats.index).ffill()

    frames = build_strategy_frames(result, logret, prices["close"], vix_ev, frozen, oos_dates, target_vol, leverage_cap)

    windows = [w for w in default_windows() if len(_window_dates(oos_dates, w)) >= 30]
    per_window_sharpe: Dict[str, Dict[str, float]] = {}
    for w in windows:
        wd = _window_dates(oos_dates, w)
        tbl = metrics_table(frames, wd, target_vol, frozen.ann)
        share = regime_time_share(result.posteriors.loc[wd, "hard_label"])
        tag = f"{w.name}{'  [DRAWDOWN]' if w.drawdown else ''}"
        print(f"\n--- {tag}  ({wd.min().date()}..{wd.max().date()}, target {target_vol:.0%}) ---")
        print(_fmt(tbl))
        print("  regime%: " + ", ".join(f"{k} {v:.0%}" for k, v in share.items()))
        per_window_sharpe[w.name] = {"drawdown": w.drawdown,
                                     "HMM": tbl.loc["HMM-volTgt", "Sharpe"],
                                     "RV": tbl.loc["RV-volTgt", "Sharpe"]}

    print("\n--- AGGREGATE over all OOS windows ---")
    agg = metrics_table(frames, oos_dates, target_vol, frozen.ann)
    print(_fmt(agg))

    # ---------- target-vol sensitivity (reported, not tuned) ----------
    _banner("TARGET-VOL SENSITIVITY (HMM vs RV; reported, not tuned)")
    sens = {}
    for tv in (0.10, 0.12, 0.15):
        f2 = build_strategy_frames(result, logret, prices["close"], vix_ev, frozen, oos_dates, tv, leverage_cap)
        t2 = metrics_table(f2, oos_dates, tv, frozen.ann)
        sens[f"target {tv:.0%}"] = {"HMM_Sharpe": t2.loc["HMM-volTgt", "Sharpe"],
                                    "RV_Sharpe": t2.loc["RV-volTgt", "Sharpe"],
                                    "HMM-RV": t2.loc["HMM-volTgt", "Sharpe"] - t2.loc["RV-volTgt", "Sharpe"]}
    print(pd.DataFrame(sens).T.to_string(float_format=lambda v: f"{v:7.3f}"))

    # ---------- HARD-STOP VERDICT ----------
    _banner("HARD-STOP VERDICT: does HMM vol-targeting beat plain rolling_std targeting?")
    dd = {k: v for k, v in per_window_sharpe.items() if v["drawdown"]}
    print("Per-DRAWDOWN-window  HMM-volTgt vs RV-volTgt Sharpe (after costs):")
    dd_wins = 0
    for name, v in dd.items():
        delta = v["HMM"] - v["RV"]
        dd_wins += int(delta > 0)
        print(f"  {name:28s} HMM {v['HMM']:5.2f}  RV {v['RV']:5.2f}  delta {delta:+.2f}"
              f"  {'HMM' if delta > 0 else 'RV'} wins")
    agg_delta = agg.loc["HMM-volTgt", "Sharpe"] - agg.loc["RV-volTgt", "Sharpe"]
    print(f"  {'AGGREGATE':28s} HMM {agg.loc['HMM-volTgt','Sharpe']:5.2f}  "
          f"RV {agg.loc['RV-volTgt','Sharpe']:5.2f}  delta {agg_delta:+.2f}")

    beats = (agg_delta > 0) and (dd and dd_wins > len(dd) / 2)
    if beats and agg_delta >= 0.15:
        print(f"\nVERDICT: HMM vol-targeting BEATS plain rolling_std targeting "
              f"(agg Sharpe {agg_delta:+.2f}, wins {dd_wins}/{len(dd)} drawdown windows). "
              "The posterior adds vol-timing value worth developing.")
    elif beats:
        print(f"\nVERDICT: HMM vol-targeting edges plain rolling_std by only {agg_delta:+.2f} "
              f"Sharpe ({dd_wins}/{len(dd)} drawdown windows) — within noise, not convincing.")
    else:
        print(f"\nVERDICT: HMM vol-targeting does NOT beat plain rolling_std targeting "
              f"(agg Sharpe {agg_delta:+.2f}, wins {dd_wins}/{len(dd)} drawdown windows).")
        print(">> HARD STOP: the HMM adds nothing over rolling_std for vol sizing. "
              "Stop developing it as a strategy; keep it ONLY as the dashboard vol flag.")

    # ---------- exploratory contrarian module ----------
    if run_bear_long:
        run_contrarian_bear_long(result, logret, frozen, windows, oos_dates, frames, leverage_cap)

    # ---------- dashboard flag (shipped regardless) ----------
    export_dashboard(result, feats, prices["close"], cfg, outdir, synthetic)

    # ---------- current state ----------
    _banner("CURRENT STATE (causal, latest OOS day)")
    cur = result.posteriors.dropna(subset=list(CANON)).iloc[-1]
    print(f"As of {cur.name.date()}: regime {cur['hard_label']}, "
          f"P(Bear)={cur['Bear']:.2f}, HMM expected daily vol {cur['hmm_expvol']:.4f} "
          f"(~{cur['hmm_expvol']*np.sqrt(cfg.ann):.0%} annualized).")
    corr = feature_collinearity(feats)
    print(f"Feature check: corr(logret,trend)={corr.loc['logret','trend']:.3f}.")


def run_contrarian_bear_long(
    result: WalkForwardResult,
    logret: pd.Series,
    cfg: Config,
    windows: List[Window],
    oos_dates: pd.DatetimeIndex,
    frames: Dict[str, pd.DataFrame],
    leverage_cap: float,
) -> None:
    _banner("EXPLORATORY ONLY - CONTRARIAN BEAR-LONG (NOT a deployable strategy)")
    print("!! WARNINGS:")
    print("   - Canonical Bear is ~8% of days: TINY sample, high estimation error.")
    print("   - The +336bp/21d forward return is sample-dependent and dominated by V-shaped")
    print("     recoveries (2020). The mapping is ASYMMETRIC and DANGEROUS in grinding/")
    print("     non-V bears (2008, 2022), where buying capitulation keeps losing.")
    print("   - This must be validated specifically on DRAWDOWN OOS windows before any trust.")
    dd = [w for w in windows if w.drawdown]
    if not dd:
        print("\n>> No drawdown OOS windows cleanly available here -> CANNOT validate. STOPPING.")
        return

    w_bear = bear_long_weight(result.posteriors.loc[oos_dates], scale=1.0, cap=leverage_cap)
    bt_bear = backtest(w_bear, logret.reindex(oos_dates), cfg.cost_bps, deadband=cfg.deadband)
    print("\nContrarian P(Bear)-long vs Buy&Hold, on DRAWDOWN windows only:")
    for w in dd:
        wd = _window_dates(oos_dates, w)
        mb = performance_metrics(bt_bear.loc[bt_bear.index.intersection(wd)], cfg.ann)
        mh = performance_metrics(frames["BuyHold"].loc[frames["BuyHold"].index.intersection(wd)], cfg.ann)
        print(f"  {w.name:28s} BearLong Sharpe {mb['Sharpe']:5.2f} (CAGR {mb['CAGR']:6.1%}, "
              f"DD {mb['MaxDD']:6.1%})  vs BuyHold {mh['Sharpe']:5.2f}")
    print("\n>> Reminder: exploratory. Even where it 'wins' it is V-shape luck on a tiny sample. "
          "Do NOT deploy without dedicated grinding-bear validation (2008/2022-style).")


def export_dashboard(result, feats, price, cfg, outdir, synthetic) -> None:
    _banner("DASHBOARD FLAG (shipped regardless of strategy outcome)")
    post = result.posteriors
    out = post[list(CANON) + ["hard", "hard_label", "hmm_expvol"]].copy()
    out = out.join(feats[["logret", "rv", "trend"]])
    out["pbear"] = post["Bear"]
    out["elevated_vol_flag"] = ((post["Bear"] >= 0.5) | (post["hard_label"] == "Bear")).astype("Int64")
    out.loc[post["hard"] < 0, "elevated_vol_flag"] = pd.NA
    out.index.name = "date"

    csv_path = os.path.join(outdir, "regime_flag.csv")
    out.to_csv(csv_path)
    print(f"Wrote {csv_path} (daily causal regime + P(Bear) + elevated_vol_flag + expected vol)")
    try:
        out.to_parquet(os.path.join(outdir, "regime_flag.parquet"))
        print(f"Wrote {os.path.join(outdir, 'regime_flag.parquet')}")
    except Exception as e:  # pragma: no cover
        print(f"(parquet skipped: {e})")
    try:
        from .plotting import plot_regimes

        p = os.path.join(outdir, "regime_flag.png")
        plot_regimes(price, post, p, title=cfg.ticker if not synthetic else "SYNTHETIC")
        print(f"Wrote {p}")
    except Exception as e:  # pragma: no cover
        print(f"(plot skipped: {e})")
