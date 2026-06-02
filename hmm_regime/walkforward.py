"""Walk-forward refit + causal labeling — closes all three leakage channels.

Leakage channel 1 (inference): labels come ONLY from forward_filter (forward pass), never
                               predict()/predict_proba(). Done in hmm_filter.
Leakage channel 2 (parameters): each fold's HMM is fit on in-fold TRAIN rows only (data up
                               to the refit point); the out-of-sample segment after the
                               refit is labeled with those frozen parameters.
Leakage channel 3 (standardization): the z-scoring mean/std are fit on the fold's TRAIN
                               rows only and then applied to that fold's OOS rows. No
                               full-sample statistics ever touch the OOS data.

Seeding across refits (amendment #5): the filtered belief is continuous in time. The last
canonical posterior of the previous fold is carried forward and used as init_dist for the
new fold (propagated one step through the NEW canonical A). Because we relabel to canonical
BEFORE filtering, the carried [Bull,Neutral,Bear] belief lines up with the new fold's
canonical states automatically — no raw-index remap needed. The very first fold is seeded
from the stationary distribution.

Output: a DataFrame on the OOS index with canonical filtered probabilities (Bull/Neutral/
Bear), the hard argmax label, plus per-fold diagnostics for reporting and stability tests.
The initial train_window rows have no causal OOS label and are marked 'warmup'.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import CANON, Config
from .hmm_filter import fit_best_of_n, forward_filter
from .labeling import canonicalize_model


@dataclass
class FoldRecord:
    fold: int
    train_lo: pd.Timestamp
    train_hi: pd.Timestamp
    oos_lo: pd.Timestamp
    oos_hi: pd.Timestamp
    loglik: float
    converged: bool
    n_iter_used: int
    n_starts: int
    transmat: np.ndarray
    means: np.ndarray
    covars: np.ndarray
    durations: np.ndarray
    stationary: np.ndarray
    vol_monotonic: bool
    state_return_vol: np.ndarray      # canonical per-state DAILY return vol, raw units (de-standardized)


@dataclass
class WalkForwardResult:
    posteriors: pd.DataFrame          # cols=[Bull,Neutral,Bear,hard,hard_label,hmm_expvol]
    folds: List[FoldRecord] = field(default_factory=list)
    n_nonconverged: int = 0
    n_vol_nonmonotonic: int = 0


def _standardizer(train: np.ndarray):
    mu = train.mean(axis=0)
    sd = train.std(axis=0, ddof=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return mu, sd


def run_walkforward(feats: pd.DataFrame, cfg: Config, seed_offset: int = 0) -> WalkForwardResult:
    """Run the rolling/expanding refit and produce causal (filtered, OOS) regime labels.

    seed_offset shifts the EM random-start stream so the stability sweep can re-run the
    whole pipeline under different seeds and measure residual label instability.
    """
    X_all = feats.to_numpy(dtype=float)
    idx = feats.index
    n = len(feats)

    post = np.full((n, cfg.n_states), np.nan)
    hard = np.full(n, -1, dtype=int)
    # hmm_expvol[t] = posterior-weighted blend of per-state DAILY return vols (raw units).
    # This is the vol-sizing signal; it is causal (filtered posterior x in-fold params).
    expvol = np.full(n, np.nan)
    folds: List[FoldRecord] = []

    carried: Optional[np.ndarray] = None  # canonical belief carried across refits
    n_nonconv = 0
    n_nonmono = 0

    t0 = cfg.train_window
    fold_id = 0
    while t0 < n:
        oos_end = min(t0 + cfg.refit_every, n)
        tr_lo = 0 if cfg.scheme == "expanding" else max(0, t0 - cfg.train_window)

        train = X_all[tr_lo:t0]
        mu, sd = _standardizer(train)
        train_s = (train - mu) / sd

        fit = fit_best_of_n(
            train_s,
            n_states=cfg.n_states,
            covariance_type=cfg.covariance_type,
            n_init=cfg.n_init,
            n_iter=cfg.n_iter,
            tol=cfg.tol,
            min_covar=cfg.min_covar,
            covars_prior=cfg.covars_prior,
            # Separate seed streams per (seed_offset, fold) with no overlap across folds
            # (stride 1009 > any sane n_init), so best-of-N starts are always distinct.
            base_seed=cfg.base_seed + 1_000_000 * seed_offset + 1009 * fold_id,
        )
        canon = canonicalize_model(fit.model, cfg.return_feature_idx, cfg.min_covar)

        # OOS rows standardized with the SAME (train-only) statistics.
        oos = X_all[t0:oos_end]
        oos_s = (oos - mu) / sd

        init = canon["stationary"] if carried is None else carried
        alpha, _ = forward_filter(
            oos_s, canon["transmat"], canon["means"], canon["covars"], init, propagate_init=True
        )
        post[t0:oos_end] = alpha
        hard[t0:oos_end] = alpha.argmax(axis=1)
        carried = alpha[-1].copy()  # canonical belief -> next fold

        # De-standardize each canonical state's return-feature std back to raw daily-return
        # units: z = (x - mu)/sd  =>  std(x | state) = std(z | state) * sd_logret. Then the
        # per-day expected vol is the filtered-posterior-weighted blend over states.
        ri = cfg.return_feature_idx
        state_ret_vol = np.sqrt(canon["covars"][:, ri, ri]) * sd[ri]
        expvol[t0:oos_end] = alpha @ state_ret_vol

        if not fit.converged:
            n_nonconv += 1
        if not canon["vol_monotonic"]:
            n_nonmono += 1

        folds.append(
            FoldRecord(
                fold=fold_id,
                train_lo=idx[tr_lo],
                train_hi=idx[t0 - 1],
                oos_lo=idx[t0],
                oos_hi=idx[oos_end - 1],
                loglik=fit.loglik,
                converged=fit.converged,
                n_iter_used=fit.n_iter_used,
                n_starts=fit.n_starts,
                transmat=canon["transmat"],
                means=canon["means"],
                covars=canon["covars"],
                durations=canon["durations"],
                stationary=canon["stationary"],
                vol_monotonic=canon["vol_monotonic"],
                state_return_vol=state_ret_vol,
            )
        )
        fold_id += 1
        t0 = oos_end

    out = pd.DataFrame(post, index=idx, columns=list(CANON))
    out["hard"] = hard
    out["hard_label"] = [CANON[h] if h >= 0 else "warmup" for h in hard]
    out["hmm_expvol"] = expvol
    return WalkForwardResult(
        posteriors=out, folds=folds, n_nonconverged=n_nonconv, n_vol_nonmonotonic=n_nonmono
    )


def oos_index(result: WalkForwardResult) -> pd.DatetimeIndex:
    """Dates with a real causal OOS label (warmup excluded)."""
    p = result.posteriors
    return p.index[p["hard"] >= 0]
