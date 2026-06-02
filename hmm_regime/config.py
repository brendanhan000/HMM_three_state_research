"""Central configuration for the regime detector.

Every knob the harness can vary lives here so that (a) runs are reproducible from
one object and (b) the lockbox discipline is enforceable: config *selection* happens
on pre-lockbox data only, and the chosen Config is then frozen and applied once to
the lockbox.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Optional, Tuple

# Canonical regime names, in canonical order. Index 0 == Bull, 1 == Neutral, 2 == Bear.
# This ordering is produced by labeling.canonical_order and is invariant across refits.
CANON: Tuple[str, str, str] = ("Bull", "Neutral", "Bear")


@dataclass(frozen=True)
class Config:
    # ---- data ----
    ticker: str = "SPY"
    start: str = "2007-01-01"
    end: Optional[str] = None  # None -> today

    # ---- features (deliberately 3; see features.py for the per-feature justification) ----
    rv_window: int = 21          # realized-vol lookback (~1 trading month)
    ma_fast: int = 20            # trend = log(MA_fast / MA_slow)
    ma_slow: int = 100
    return_feature_idx: int = 0  # log-return is feature column 0; canonical sort keys off it

    # ---- HMM ----
    n_states: int = 3
    covariance_type: str = "full"   # {"full","diag"}; selected on pre-lockbox
    n_init: int = 10                # best-of-N random starts per fold (EM robustness)
    n_iter: int = 200               # EM max iterations
    tol: float = 1e-4
    min_covar: float = 1e-3         # variance floor (regularization)
    covars_prior: float = 1e-2      # inverse-Wishart-ish prior weight (regularization)
    base_seed: int = 12345

    # ---- walk-forward ----
    scheme: str = "expanding"       # {"expanding","rolling"}
    train_window: int = 1000        # initial train (expanding) or fixed window (rolling); ~4y
    refit_every: int = 21           # refit cadence in trading days (~monthly)

    # ---- lockbox ----
    lockbox_years: float = 2.0      # final, never-touched-during-selection holdout

    # ---- strategy ----
    neutral_weights: Tuple[float, ...] = (0.0, 0.5, 1.0)  # SWEEP, not tuned
    headline_neutral: float = 0.5
    cost_bps: float = 2.0           # per unit of turnover (one side), basis points; SPY is cheap
    deadband: float = 0.10          # no-trade band on |Δw| for the deadband variant

    # ---- validation ----
    stability_seeds: Tuple[int, ...] = (0, 1, 2, 3, 4)
    ann: int = 252

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)


def candidate_grid(base: Config) -> List[Config]:
    """Small, transparent grid for config SELECTION (done on pre-lockbox only).

    Kept intentionally tiny: every extra axis is another way to overfit the harness.
    Neutral weight is NOT in this grid (it is a reported sweep, never selected).
    """
    grid: List[Config] = []
    for cov in ("full", "diag"):
        for (mf, ms) in ((20, 100), (50, 200)):
            grid.append(base.with_(covariance_type=cov, ma_fast=mf, ma_slow=ms))
    return grid


def quick_overrides(cfg: Config) -> Config:
    """Faster settings for smoke-testing the whole pipeline end-to-end."""
    return cfg.with_(n_init=3, n_iter=60, refit_every=63, stability_seeds=(0, 1, 2))
