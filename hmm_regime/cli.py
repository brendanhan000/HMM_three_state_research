"""End-to-end run with lockbox discipline.

Pipeline:
  1. Load data (real SPY via yfinance, or --synthetic).
  2. Split off a FINAL LOCKBOX (last `lockbox_years`) that selection never touches.
  3. PHASE 1 - config selection on PRE-LOCKBOX only: evaluate every candidate config and
     PRINT its OOS metrics, then freeze the one with the best pre-lockbox headline Sharpe.
  4. PHASE 2 - score the LOCKBOX exactly once with the frozen config.
  5. Diagnostics: feature collinearity, EM convergence, neutral characterization, seed
     stability. Outputs: parquet+csv, plot, one-block summary, guardrail note, verdict.

Neutral weight is reported as a {0,0.5,1} sweep, never selected. The verdict does not bury
a null result.
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import CANON, Config, candidate_grid, quick_overrides
from .data import load_prices, split_lockbox, synthetic_prices
from .features import build_features, feature_collinearity
from .strategy import hmm_target_weight
from .validation import (
    build_bakeoff,
    characterize_states,
    stability_sweep,
    verdict,
)
from .walkforward import WalkForwardResult, run_walkforward

warnings.filterwarnings("ignore")
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)

GUARDRAIL = """\
GUARDRAILS / HONESTY NOTE
  * Regimes are a MODEL CONSTRUCT, not observable truth. There is no ground-truth regime
    label, so 'accuracy' is undefined; the only honest question is whether conditioning on
    the regime improves OUT-OF-SAMPLE, cost-adjusted, risk-adjusted returns vs simple
    baselines. This harness is built to answer that, skeptically.
  * Daily-bar 3-state Gaussian HMMs are prone to OVERFITTING and PARAMETER DRIFT. Treat the
    state means/covariances and the strategy edge as fragile. Re-read the stability and
    lockbox sections before trusting anything here.
  * All historical labels are FILTERED (online) — produced using only data up to each date.
    They are not the smoothed labels you would get from a full-sample fit, and will look
    'noisier' than a hindsight Viterbi path. That noise is the honest cost of no lookahead.
"""


def _banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def _fmt(tbl: pd.DataFrame) -> str:
    show = tbl.copy()
    for c in ("CAGR", "Vol", "MaxDD", "MeanExposure"):
        if c in show:
            show[c] = show[c].map(lambda v: f"{v:6.1%}" if pd.notna(v) else "   nan")
    for c in ("Sharpe", "Sortino", "Turnover"):
        if c in show:
            show[c] = show[c].map(lambda v: f"{v:6.2f}" if pd.notna(v) else "   nan")
    if "N" in show:
        show["N"] = show["N"].map(lambda v: f"{int(v)}")
    return show.to_string()


def _eval_window(feats: pd.DataFrame, boundary: pd.Timestamp, side: str) -> Tuple[pd.Timestamp, pd.Timestamp]:
    if side == "pre":
        return feats.index.min(), boundary
    return boundary + pd.Timedelta(days=1), feats.index.max()


def run(cfg: Config, synthetic: bool, do_search: bool, outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)

    # ---------- data ----------
    _banner("DATA")
    if synthetic:
        prices, true_state = synthetic_prices(seed=7)
        print(f"Synthetic 3-regime data: {len(prices)} days "
              f"{prices.index.min().date()}..{prices.index.max().date()} "
              "(offline; plumbing + recovery sanity only, NOT a real bake-off)")
    else:
        prices = load_prices(cfg.ticker, cfg.start, cfg.end)
        print(f"{cfg.ticker} adjusted daily: {len(prices)} days "
              f"{prices.index.min().date()}..{prices.index.max().date()} (yfinance, auto_adjust)")

    # Lockbox boundary is date-based and identical across configs (same last date).
    _, _, boundary = split_lockbox(prices, cfg.lockbox_years)
    print(f"Lockbox boundary: train/select on <= {boundary.date()}, "
          f"score ONCE on > {boundary.date()} (~{cfg.lockbox_years:g}y held out).")

    # ---------- PHASE 1: config selection on pre-lockbox ----------
    _banner("PHASE 1 - CONFIG SELECTION (pre-lockbox only; lockbox untouched)")
    grid: List[Config] = candidate_grid(cfg) if do_search else [cfg]
    print(f"Selection rule (pre-committed): pick the config with the highest PRE-LOCKBOX "
          f"headline Sharpe (n={cfg.headline_neutral:g}, +deadband). Neutral weight is a "
          f"reported sweep, never selected.\n")

    selection_rows = {}
    best_cfg: Optional[Config] = None
    best_sharpe = -np.inf
    for i, c in enumerate(grid):
        feats_c = build_features(prices, c.rv_window, c.ma_fast, c.ma_slow)
        pre_feats = feats_c.loc[feats_c.index <= boundary]
        logret = feats_c["logret"]
        res = run_walkforward(pre_feats, c, seed_offset=0)
        win = _eval_window(pre_feats, boundary, "pre")
        bk = build_bakeoff(res, logret, prices["close"], feats_c["rv"], c, win, "pre-lockbox")
        tag = f"cov={c.covariance_type},ma={c.ma_fast}/{c.ma_slow}"
        head = f"HMM n={c.headline_neutral:g}+band"
        sh = bk.loc[head, "Sharpe"] if (not bk.empty and head in bk.index) else np.nan
        selection_rows[tag] = {
            "headline_Sharpe": sh,
            "headline_CAGR": bk.loc[head, "CAGR"] if not bk.empty else np.nan,
            "headline_MaxDD": bk.loc[head, "MaxDD"] if not bk.empty else np.nan,
            "BuyHold_Sharpe": bk.loc["BuyHold", "Sharpe"] if not bk.empty else np.nan,
            "nonconv_folds": res.n_nonconverged,
            "vol_nonmono_folds": res.n_vol_nonmonotonic,
        }
        print(f"[{i+1}/{len(grid)}] {tag}")
        print(_fmt(bk))
        print()
        if np.isfinite(sh) and sh > best_sharpe:
            best_sharpe, best_cfg = sh, c

    sel_tbl = pd.DataFrame(selection_rows).T
    print("Config selection summary (pre-lockbox):")
    print(sel_tbl.to_string(float_format=lambda v: f"{v:7.3f}"))
    assert best_cfg is not None, "No config produced a finite Sharpe."
    frozen = best_cfg
    print(f"\nFROZEN CONFIG: cov={frozen.covariance_type}, ma={frozen.ma_fast}/{frozen.ma_slow} "
          f"(pre-lockbox headline Sharpe {best_sharpe:.3f}). This is now locked.")

    # ---------- PHASE 2: lockbox scored once with frozen config ----------
    _banner("PHASE 2 - LOCKBOX SCORED ONCE (frozen config)")
    feats = build_features(prices, frozen.rv_window, frozen.ma_fast, frozen.ma_slow)
    logret = feats["logret"]
    result = run_walkforward(feats, frozen, seed_offset=0)  # full timeline, frozen cfg

    pre_win = _eval_window(feats, boundary, "pre")
    lock_win = _eval_window(feats, boundary, "lock")
    bk_pre = build_bakeoff(result, logret, prices["close"], feats["rv"], frozen, pre_win, "pre-lockbox")
    bk_lock = build_bakeoff(result, logret, prices["close"], feats["rv"], frozen, lock_win, "LOCKBOX")

    print("Pre-lockbox bake-off (context; frozen config):")
    print(_fmt(bk_pre))
    print(f"  Regime time-share (pre): "
          + ", ".join(f"{k} {v:.0%}" for k, v in bk_pre.attrs.get("regime_share", {}).items()))
    print("\nLOCKBOX bake-off (scored exactly once):")
    print(_fmt(bk_lock))
    print(f"  Regime time-share (lockbox): "
          + ", ".join(f"{k} {v:.0%}" for k, v in bk_lock.attrs.get("regime_share", {}).items()))

    # ---------- diagnostics ----------
    _banner("DIAGNOSTICS")
    corr = feature_collinearity(feats)
    print("Feature correlation (confirm trend vs logret low collinearity):")
    print(corr.to_string(float_format=lambda v: f"{v:6.2f}"))
    print(f"  corr(logret, trend) = {corr.loc['logret','trend']:.3f}  "
          f"corr(logret, rv) = {corr.loc['logret','rv']:.3f}")

    nconv = sum(1 for f in result.folds if not f.converged)
    print(f"\nEM: {len(result.folds)} folds, {nconv} hit n_iter without converging, "
          f"{result.n_vol_nonmonotonic} folds with non-monotone vol ordering "
          f"(return/vol disagreement).")
    last = result.folds[-1]
    print(f"\nMost-recent fold (train {last.train_lo.date()}..{last.train_hi.date()}), CANONICAL:")
    print("  Transition matrix [rows=from, cols=to] Bull/Neutral/Bear:")
    print(pd.DataFrame(last.transmat, index=CANON, columns=CANON).to_string(float_format=lambda v: f"{v:6.3f}"))
    print("  Expected durations (days): " + ", ".join(f"{n}={d:.1f}" for n, d in zip(CANON, last.durations)))
    print("  Stationary dist: " + ", ".join(f"{n}={p:.2f}" for n, p in zip(CANON, last.stationary)))
    print("  Per-state mean of standardized features [logret, rv, trend]:")
    print(pd.DataFrame(last.means, index=CANON, columns=["logret", "rv", "trend"]).to_string(float_format=lambda v: f"{v:6.2f}"))

    _banner("NEUTRAL STATE CHARACTERIZATION (economic regime or transition bucket?)")
    char = characterize_states(result, logret, frozen)
    print(char.to_string(float_format=lambda v: f"{v:8.2f}"))
    if char.attrs.get("neutral_is_transition"):
        print("\n>> Neutral looks like a TRANSITION/UNCERTAINTY bucket (near-zero forward mean, "
              "short dwell). DOWNWEIGHT confidence in any Neutral-mapped exposure.")
    else:
        print("\n>> Neutral carries economic content (non-trivial forward mean and/or persistence).")

    _banner("SEED-STABILITY SWEEP (residual instability AFTER best-of-N)")
    stab = stability_sweep(feats, logret, frozen, pre_win, result)
    print(f"Seeds {stab['seeds']}")
    print("  Hard-label disagreement vs reference, per seed: "
          + ", ".join(f"{d:.1%}" for d in stab["label_disagreement"]))
    print(f"  Max label disagreement: {stab['max_disagreement']:.1%}")
    print("  Headline Sharpe per seed: " + ", ".join(f"{s:.2f}" for s in stab["sharpes"]))
    print(f"  Sharpe range across seeds: {stab['sharpe_range']:.2f}")
    if stab["low_confidence"]:
        print("\n>> LOW CONFIDENCE: regime sequence and/or metrics move materially across seeds.")
    else:
        print("\n>> Stability acceptable after best-of-N (but see the overfitting guardrail).")

    # ---------- outputs ----------
    _banner("OUTPUTS")
    out = result.posteriors.join(feats[["logret", "rv", "trend"]])
    out.index.name = "date"
    csv_path = os.path.join(outdir, "regimes.csv")
    pq_path = os.path.join(outdir, "regimes.parquet")
    out.to_csv(csv_path)
    try:
        out.to_parquet(pq_path)
        wrote_pq = True
    except Exception as e:  # pragma: no cover
        wrote_pq = False
        print(f"(parquet skipped: {e})")
    plot_path = os.path.join(outdir, "regimes.png")
    try:
        from .plotting import plot_regimes

        plot_regimes(prices["close"], result.posteriors, plot_path, title=cfg.ticker if not synthetic else "SYNTHETIC")
        wrote_plot = True
    except Exception as e:  # pragma: no cover
        wrote_plot = False
        print(f"(plot skipped: {e})")
    print(f"Wrote {csv_path}")
    if wrote_pq:
        print(f"Wrote {pq_path}")
    if wrote_plot:
        print(f"Wrote {plot_path}")

    # ---------- one-block summary ----------
    cur = result.posteriors.dropna(subset=list(CANON)).iloc[-1]
    cur_date = cur.name.date()
    dur = dict(zip(CANON, last.durations))
    _banner("CURRENT STATE & HEAD-TO-HEAD VERDICT")
    print(f"As of {cur_date} (latest OOS day):")
    print(f"  Current hard regime : {cur['hard_label']}")
    print(f"  Filtered P          : Bull {cur['Bull']:.2f}  Neutral {cur['Neutral']:.2f}  Bear {cur['Bear']:.2f}")
    print(f"  Expected duration of current regime: ~{dur[cur['hard_label']]:.0f} trading days "
          f"(from latest transition matrix)")
    print()
    print(verdict(bk_lock, frozen, char.attrs.get("neutral_is_transition", False), stab["low_confidence"]))
    print("\n(For context, pre-lockbox verdict:)")
    print(verdict(bk_pre, frozen, char.attrs.get("neutral_is_transition", False), stab["low_confidence"]))

    print("\n" + GUARDRAIL)

    if synthetic:
        # Sanity: how well did filtered hard labels line up with the known latent state?
        _banner("SYNTHETIC SANITY (recovery vs known latent state)")
        ts = true_state.reindex(result.posteriors.index)
        m = result.posteriors["hard"] >= 0
        agree = float((result.posteriors.loc[m, "hard"].values == ts[m].values).mean())
        print(f"Filtered hard-label agreement with TRUE synthetic state (causal): {agree:.1%}")
        print("(Not a metric for real data — there is no true state there.)")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="3-state HMM regime detector for SPY (causal + skeptical).")
    p.add_argument("--ticker", default="SPY")
    p.add_argument("--start", default="2007-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--synthetic", action="store_true", help="use offline synthetic 3-regime data")
    p.add_argument("--quick", action="store_true", help="faster settings for a smoke run")
    p.add_argument("--no-search", action="store_true", help="skip the config grid; use base config")
    p.add_argument("--cost-bps", type=float, default=None, help="override turnover cost (bps/side)")
    p.add_argument("--n-init", type=int, default=None, help="best-of-N EM random starts per fold")
    p.add_argument("--refit-every", type=int, default=None, help="walk-forward refit cadence (trading days)")
    p.add_argument("--stability-seeds", type=int, default=None, help="number of seeds in the stability sweep")
    p.add_argument("--eval", choices=["volsizing", "directional"], default="volsizing",
                   help="volsizing = HMM vol-targeting bake-off (default); directional = the (retired) long/flat study")
    p.add_argument("--target-vol", type=float, default=0.12, help="annualized vol target for vol-sizing")
    p.add_argument("--dev-end", default="2015-12-31", help="config-selection block end (drawdown windows held out after it)")
    p.add_argument("--leverage-cap", type=float, default=1.0, help="max exposure for vol-targeting (1.0 = no leverage)")
    p.add_argument("--bear-long", action="store_true", help="run the exploratory (non-deployable) contrarian Bear-long module")
    p.add_argument("--outdir", default="outputs")
    a = p.parse_args(argv)

    cfg = Config(ticker=a.ticker, start=a.start, end=a.end)
    if a.cost_bps is not None:
        cfg = cfg.with_(cost_bps=a.cost_bps)
    if a.quick:
        cfg = quick_overrides(cfg)
    # Explicit flags win over --quick presets.
    if a.n_init is not None:
        cfg = cfg.with_(n_init=a.n_init)
    if a.refit_every is not None:
        cfg = cfg.with_(refit_every=a.refit_every)
    if a.stability_seeds is not None:
        cfg = cfg.with_(stability_seeds=tuple(range(a.stability_seeds)))

    if a.eval == "volsizing":
        from .volsizing import run_volsizing

        run_volsizing(cfg, synthetic=a.synthetic, do_search=not a.no_search, outdir=a.outdir,
                      target_vol=a.target_vol, dev_end=a.dev_end, leverage_cap=a.leverage_cap,
                      run_bear_long=a.bear_long)
    else:
        run(cfg, synthetic=a.synthetic, do_search=not a.no_search, outdir=a.outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
