# hmm_regime — a causally-correct 3-state HMM regime detector for SPY

A research-grade, deliberately skeptical regime detector. It fits a 3-state Gaussian HMM
to a small, economically-motivated feature set and asks **one** honest question: does
conditioning on the regime improve **out-of-sample, cost-adjusted, risk-adjusted** returns
versus simple baselines? There is no ground-truth regime label, so "accuracy" is undefined
and never reported. The model is treated as **guilty until proven useful**.

## Why this is not a toy

Three kinds of lookahead are closed explicitly:

1. **Inference** — historical labels come *only* from an explicit **forward filter**
   (`hmm_filter.forward_filter`): `alpha_t = P(state_t | data up to t)`. We never use
   `predict()` (full-sample Viterbi) or `predict_proba()` (smoothing), both of which use
   future data via the backward pass.
2. **Parameters** — the HMM is refit walk-forward; each fold trains on data up to the refit
   point and labels only the out-of-sample segment after it.
3. **Standardization** — z-scoring stats are fit on in-fold train rows only and applied to
   that fold's OOS rows. No full-sample statistics touch OOS data.

Plus a **final lockbox** (last ~2y) that config selection never touches and that is scored
exactly once, so the harness itself can't be overfit by knob-twiddling.

## Install

Requires **Python 3.11+** (per spec).

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .            # or: pip install -r <the deps in pyproject>
pip install -e ".[test]"    # for pytest
```

## Run

```bash
# Real SPY via yfinance (no key), full config search + lockbox:
python -m hmm_regime.cli --ticker SPY --start 2007-01-01

# Fast smoke run on offline synthetic 3-regime data:
python -m hmm_regime.cli --synthetic --quick

# Flags:
#   --no-search        skip the config grid; use the base config
#   --n-init N         best-of-N EM random starts per fold (EM robustness)
#   --refit-every D    walk-forward refit cadence in trading days
#   --stability-seeds K  number of seeds in the residual-instability sweep
#   --cost-bps B       turnover cost in bps per side
#   --start --end --ticker --outdir
#
# Tip: on machines with many cores, pin BLAS threads so the many tiny 3-state fits
# don't oversubscribe:  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m hmm_regime.cli ...
```

Outputs land in `outputs/`:
- `regimes.csv` / `regimes.parquet` — date, filtered Bull/Neutral/Bear probabilities, hard
  regime, and the raw feature values (for a dashboard).
- `regimes.png` — price colored by filtered regime with the posterior panel below.
- stdout — the bake-off tables, neutral-state characterization, seed-stability sweep, the
  one-block current-state summary, and a plain-language verdict that does **not** bury a null.

## The model in one paragraph

Features (3, justified in `features.py`): 1-day log return of adjusted close; realized
volatility (21-day rolling std); and a trend term `log(MA_fast/MA_slow)`. After every fit the
three raw states are mapped to canonical `{Bull, Neutral, Bear}` by sorting on **(mean
return, then volatility)** — so a label means the same thing across every refit and seed
(`labeling.py`). EM is run **best-of-N** random starts per fold (hmmlearn has no `n_init`),
with covariance regularization, so the seed-stability sweep measures the instability that
*remains* after best-of-N — the honest number.

## Tests

```bash
pytest
```

- `test_causal_filter.py` — appending future data does not change earlier filtered labels
  (both the filter recursion and the whole walk-forward pipeline). This is the direct
  lookahead test.
- `test_labeler.py` — the canonical labeler is invariant to raw-state permutation and stable
  across seeds (label switching is solved).

## Honest caveats

Regimes are a **model construct**, not observable truth. Daily-bar 3-state Gaussian HMMs
overfit and drift. The filtered labels look noisier than a hindsight Viterbi path — that
noise is the cost of having no lookahead. Read the stability and lockbox output before
trusting anything.
