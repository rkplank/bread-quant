"""Overfitting checks: is a backtest result real, or the best of many lucky tries?

Every idea we test is another lottery ticket. Try enough rules and one will look great by
chance. These functions put a number on that (Bailey & Lopez de Prado):

- probabilistic_sharpe(returns, sr_benchmark): probability the true Sharpe beats a benchmark,
  allowing for sample length, skew and fat tails.
- expected_max_sharpe(n_trials, sr_std): the Sharpe the BEST of n useless strategies would show
  by luck alone.
- deflated_sharpe(returns, n_trials, sr_std): probability the strategy's Sharpe beats that luck
  bar. Rule of thumb for this repo: below 0.95, treat it as not proven.
- pbo(perf_matrix): probability of backtest overfitting via combinatorially symmetric
  cross-validation. Give it one column of period returns per parameter setting you tried; it
  measures how often the in-sample winner ends up below median out of sample. Above ~0.5 means
  picking the best setting is no better than picking at random.

Sharpe ratios here are per period (daily returns -> daily Sharpe); annualize only for display.
No scipy needed.
"""
from __future__ import annotations

import itertools
import math
from statistics import NormalDist

import numpy as np
import pandas as pd

_N = NormalDist()
EULER_GAMMA = 0.5772156649015329


def sharpe(returns) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd > 0 else 0.0


def probabilistic_sharpe(returns, sr_benchmark: float = 0.0) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    n = len(r)
    if n < 3:
        return float("nan")
    sr = sharpe(r)
    z = (r - r.mean()) / r.std(ddof=0)
    skew, kurt = float((z ** 3).mean()), float((z ** 4).mean())
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    if denom <= 0:
        return float("nan")
    return _N.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / math.sqrt(denom))


def expected_max_sharpe(n_trials: int, sr_std: float) -> float:
    """Expected best Sharpe among n_trials strategies whose true Sharpe is zero."""
    if n_trials <= 1:
        return 0.0
    a = _N.inv_cdf(1 - 1 / n_trials)
    b = _N.inv_cdf(1 - 1 / (n_trials * math.e))
    return sr_std * ((1 - EULER_GAMMA) * a + EULER_GAMMA * b)


def deflated_sharpe(returns, n_trials: int, sr_std: float | None = None, trial_sharpes=None) -> float:
    """Probability the Sharpe is real after accounting for n_trials attempts.

    sr_std: spread of Sharpe ratios across the trials (per period). Pass trial_sharpes instead
    to compute it, or leave both empty to use the textbook null spread 1/sqrt(T)."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        sr_std = float(np.std(trial_sharpes, ddof=1))
    if sr_std is None:
        sr_std = 1 / math.sqrt(max(len(r) - 1, 1))
    return probabilistic_sharpe(r, expected_max_sharpe(n_trials, sr_std))


def pbo(perf: pd.DataFrame, n_splits: int = 16) -> float:
    """Probability of backtest overfitting (CSCV). perf: rows = periods, columns = settings."""
    m = perf.dropna(how="all").to_numpy(dtype=float)
    if m.shape[1] < 2:
        raise ValueError("need at least 2 settings (columns)")
    n_splits -= n_splits % 2
    blocks = np.array_split(np.arange(len(m)), n_splits)
    logits = []
    for is_idx in itertools.combinations(range(n_splits), n_splits // 2):
        oos_idx = [i for i in range(n_splits) if i not in is_idx]
        is_rows = np.concatenate([blocks[i] for i in is_idx])
        oos_rows = np.concatenate([blocks[i] for i in oos_idx])
        is_sr = _col_sharpe(m[is_rows])
        oos_sr = _col_sharpe(m[oos_rows])
        best = int(np.nanargmax(is_sr))
        rank = (oos_sr < oos_sr[best]).sum() + 0.5 * ((oos_sr == oos_sr[best]).sum() - 1)
        w = (rank + 0.5) / len(oos_sr)  # relative OOS rank of the IS winner, in (0, 1)
        logits.append(math.log(w / (1 - w)))
    return float(np.mean(np.array(logits) <= 0))


def _col_sharpe(m: np.ndarray) -> np.ndarray:
    sd = np.nanstd(m, axis=0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, np.nanmean(m, axis=0) / sd, 0.0)


def report(returns, n_trials: int, periods_per_year: int = 252, trial_sharpes=None) -> str:
    sr = sharpe(returns)
    dsr = deflated_sharpe(returns, n_trials, trial_sharpes=trial_sharpes)
    verdict = "passes" if dsr >= 0.95 else "NOT proven"
    return (f"Sharpe {sr * math.sqrt(periods_per_year):.2f}/yr | PSR(>0) {probabilistic_sharpe(returns):.2f} | "
            f"Deflated Sharpe ({n_trials} trials) {dsr:.2f} -> {verdict}")
