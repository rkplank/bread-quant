"""Mechanics of irrx_precheck.py on synthetic data (no network)."""
import numpy as np
import pandas as pd

import irrx_precheck as ip

FRENCH_SAMPLE = """This file was created by CMPT_ME_PRIOR_RETS using the 202610 CRSP database.

  Average Value Weighted Returns -- Monthly
,SMALL LoPRIOR,ME1 PRIOR2,SMALL HiPRIOR,BIG LoPRIOR,ME2 PRIOR2,BIG HiPRIOR
192601,   1.00,   2.00,   3.00,   4.00,   5.00,   1.50
192602,  -99.99,   2.00,   3.00,   2.00,   5.00,   3.00

  Average Equal Weighted Returns -- Monthly
,SMALL LoPRIOR,ME1 PRIOR2,SMALL HiPRIOR,BIG LoPRIOR,ME2 PRIOR2,BIG HiPRIOR
192601,   9.00,   9.00,   9.00,   9.00,   9.00,   9.00
"""


def test_parse_reads_first_block_and_masks_missing():
    df = ip.parse_french_monthly(FRENCH_SAMPLE)
    assert len(df) == 2
    assert str(df.index[0]) == "1926-01"
    assert np.isnan(df.iloc[1, 0])
    s = ip.big_str(df)
    assert list(s.round(2)) == [2.5, -1.0]


def test_industry_reversal_uses_prior_month_ranks():
    idx = pd.period_range("2000-01", periods=3, freq="M")
    # 4 industries; month 1 ranks A<B<C<D, month 2 returns reverse
    ind = pd.DataFrame({"A": [-5, 4, 0], "B": [-1, 3, 0], "C": [1, 2, 0], "D": [5, 1, 0]}, index=idx, dtype=float)
    s = ip.industry_reversal(ind, n=1)
    assert s.loc[idx[1]] == 4 - 1  # long A (prior loser), short D (prior winner)


def test_nw_ols_recovers_alpha():
    rng = np.random.default_rng(0)
    n = 600
    x = rng.normal(0, 3, n)
    m = rng.normal(0, 4, n)
    y = 0.5 + 0.8 * x + 0.1 * m + rng.normal(0, 1, n)
    b, se = ip.nw_ols(y, np.column_stack([np.ones(n), x, m]))
    assert abs(b[0] - 0.5) < 0.15 and abs(b[1] - 0.8) < 0.05
    assert b[0] / se[0] > 4


def _frame(alpha, start="1964-01", end="2026-09", seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.period_range(start, end, freq="M")
    ind = rng.normal(-0.3, 2, len(idx))
    mkt = rng.normal(0.6, 4, len(idx))
    a = np.array([alpha(p) for p in idx])
    y = a + 0.7 * ind + rng.normal(0, 1, len(idx))
    return pd.DataFrame({"STR_big": y, "INDREV": ind, "MKT": mkt}, index=idx)


def _verdict(df):
    return ip.verdict(*(ip.fit(df, "STR_big", p) for p in (ip.VALID, ip.TEST, ip.RECENT)))


def test_verdict_pass_fail_inconclusive():
    assert _verdict(_frame(lambda p: 0.8))[0] == "PASS"
    # alive before 2005, dead after
    assert _verdict(_frame(lambda p: 0.8 if p.year < 2005 else 0.0))[0] == "FAIL"
    # alive 2005-2014, dead since 2015 -> recent gate fails
    v, why = _verdict(_frame(lambda p: 0.8 if p.year < 2015 else -0.6))
    assert v == "FAIL" and any("2015+" in w for w in why)
    # proxy blind even pre-2005
    assert _verdict(_frame(lambda p: 0.0))[0] == "INCONCLUSIVE"
