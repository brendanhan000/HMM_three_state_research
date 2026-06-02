"""Causally-correct 3-state Gaussian HMM regime detector for SPY + skeptical validation.

Public surface (kept small on purpose — this is a package, not a framework):
  Config, candidate_grid          -- configuration & the selection grid
  load_prices, synthetic_prices   -- data
  build_features                  -- the three causal features
  forward_filter, fit_best_of_n   -- the causal inference core
  canonicalize_model              -- deterministic state labeling
  run_walkforward                 -- walk-forward refit + causal labels
  build_bakeoff, verdict          -- the head-to-head harness
"""
from __future__ import annotations

from .config import CANON, Config, candidate_grid, quick_overrides
from .data import load_prices, split_lockbox, synthetic_prices
from .features import FEATURE_NAMES, build_features, feature_collinearity
from .hmm_filter import fit_best_of_n, forward_filter
from .labeling import canonical_order, canonicalize_model, relabel
from .strategy import backtest, hmm_target_weight, performance_metrics
from .validation import build_bakeoff, characterize_states, stability_sweep, verdict
from .walkforward import oos_index, run_walkforward

__all__ = [
    "CANON", "Config", "candidate_grid", "quick_overrides",
    "load_prices", "split_lockbox", "synthetic_prices",
    "FEATURE_NAMES", "build_features", "feature_collinearity",
    "fit_best_of_n", "forward_filter",
    "canonical_order", "canonicalize_model", "relabel",
    "run_walkforward", "oos_index",
    "build_bakeoff", "characterize_states", "stability_sweep", "verdict",
]
