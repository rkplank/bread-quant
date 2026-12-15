import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from bread.insiders import parse_quarter, quarters, shares_at
from insider_test import build_events, find_signals, outcome, portfolio, stats, verdict


def _buys(rows):
    df = pd.DataFrame(rows, columns=["issuer_cik", "owner_cik", "trade_date", "filed", "value"])
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["filed"] = pd.to_datetime(df["filed"])
    df["accession"] = [f"a{i}" for i in range(len(df))]
    df["trans_sk"] = 1
    df["symbol"] = "XYZ"
    return df


def test_signal_needs_two_insiders_and_value_and_uses_filing_date():
    b = _buys([(1, 10, "2015-03-02", "2015-03-04", 60_000),
               (1, 11, "2015-03-20", "2015-03-24", 50_000),      # second insider, 18 days later: cluster complete
               (1, 12, "2015-04-01", "2015-04-02", 80_000),      # inside the 90-day cooldown: no new event
               (2, 20, "2015-03-02", "2015-03-03", 90_000),
               (2, 21, "2015-05-20", "2015-05-21", 90_000),      # 79 days apart: no cluster
               (3, 30, "2015-03-02", "2015-03-03", 30_000),
               (3, 31, "2015-03-05", "2015-03-06", 30_000)])     # $60k total: too small
    s = find_signals(b)
    assert list(s["issuer_cik"]) == [1]
    assert s["signal"].iloc[0] == pd.Timestamp("2015-03-24")    # the filing that completed it, not the trade
    assert s["n_insiders"].iloc[0] == 2 and s["value"].iloc[0] == 110_000


def test_signal_does_not_use_filings_not_yet_known():
    # insider 11 traded inside the window but filed late: the cluster only completes on that filing date
    b = _buys([(1, 10, "2015-03-02", "2015-03-03", 60_000),
               (1, 11, "2015-03-03", "2015-04-30", 60_000)])
    s = find_signals(b)
    assert len(s) == 0 or s["signal"].iloc[0] == pd.Timestamp("2015-04-30")


def test_joint_filers_count_value_once():
    b = _buys([(1, 10, "2015-03-02", "2015-03-03", 80_000), (1, 11, "2015-03-02", "2015-03-03", 80_000)])
    b["accession"], b["trans_sk"] = "same", 7                  # one transaction, two reporting owners
    s = find_signals(b)
    assert len(s) == 0                                          # $80k, not $160k


def _px(start, n, open_, close, vol=1e6):
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"Open": open_, "High": close, "Low": open_, "Close": close, "Volume": vol}, index=idx)


def test_outcome_entry_next_open_exit_close_and_costs():
    bench = _px("2015-01-01", 200, np.full(200, 100.0), np.full(200, 100.0))
    px = _px("2015-01-01", 200, np.arange(200) + 10.0, np.arange(200) + 10.5)
    sig = bench.index[30]
    o = outcome(px, bench, sig, 63, 0.005, bench.index[-1])
    assert o["entry"] == bench.index[31]                        # next session after the filing date
    assert o["exit"] == bench.index[31 + 62]                    # 63 sessions, entry day counted
    expect = (93 + 10.5) / (31 + 10.0) - 1 - 0.01
    assert o["ret"] == pytest.approx(expect) and o["abn"] == pytest.approx(expect)


def test_outcome_books_minus_30_when_prices_stop():
    bench = _px("2015-01-01", 300, np.full(300, 100.0), np.full(300, 101.0))
    px = _px("2015-01-01", 60, np.full(60, 10.0), np.full(60, 10.0))
    o = outcome(px, bench, bench.index[30], 63, 0.0025, bench.index[-1])
    assert o["gone"] and o["ret"] == pytest.approx(-0.30 - 0.005)
    assert o["abn"] == pytest.approx(-0.305 - 0.01)


def test_unfinished_hold_is_left_out():
    bench = _px("2015-01-01", 100, np.full(100, 100.0), np.full(100, 100.0))
    px = bench.copy()
    assert outcome(px, bench, bench.index[60], 63, 0.0025, bench.index[-1]) is None


def test_build_events_screens_and_counts():
    bench = _px("2015-01-01", 400, np.full(400, 100.0), np.full(400, 100.0))
    good = _px("2015-01-01", 400, np.full(400, 10.0), np.full(400, 11.0), vol=1e5)     # $1.1M/day
    penny = _px("2015-01-01", 400, np.full(400, 1.0), np.full(400, 1.5), vol=1e7)
    illiquid = _px("2015-01-01", 400, np.full(400, 10.0), np.full(400, 10.0), vol=100)
    prices = {"GOOD": good, "PNY": penny, "ILQ": illiquid, "BIG": good}
    tickers = {1: "GOOD", 2: "PNY", 3: "ILQ", 4: "BIG", 6: "NOPX"}
    sig = pd.DataFrame({"issuer_cik": [1, 2, 3, 4, 5, 6], "symbol": "x", "signal": bench.index[50],
                        "n_insiders": 2, "value": 2e5})
    shares = {1: 10e6, 2: 50e6, 3: 10e6, 4: 1e9}                # GOOD $110M cap; BIG $11B: too big
    ev, c = build_events(sig, prices, tickers, lambda cik, w: shares.get(cik, np.nan), bench)
    tested = ev[~ev["untestable"]]
    assert list(tested["ticker"]) == ["GOOD"]
    assert tested["cost"].iloc[0] == 0.005                       # under $300M
    unt = ev[ev["untestable"]]                                   # no ticker (5) and no prices (6) count IN at -30%
    assert sorted(unt["issuer_cik"]) == [5, 6]
    assert unt["ret_63"].tolist() == pytest.approx([-0.31, -0.31])
    assert unt["abn_63"].tolist() == pytest.approx([-0.31, -0.31])   # flat IWM in this fixture
    assert c["no_ticker"] == 1 and c["no_prices"] == 1 and c["screen_price_liq"] == 2 and c["screen_cap"] == 1


def test_stats_monthly_t_and_years():
    rng = np.random.default_rng(0)
    sig = pd.to_datetime(rng.choice(pd.bdate_range("2010-01-01", "2016-12-31"), 600))
    ev = pd.DataFrame({"signal": sig, "abn_63": rng.normal(0.03, 0.2, 600), "ret_63": 0.0, "gone_63": False})
    st = stats(ev, 63)
    assert st["n"] == 600 and st["t_month"] > 0 and st["years"] == 7
    pf = {"total": 0.5, "qqq_total": 0.4}
    assert [ok for _, ok in verdict({"mean_abn": 0.03, "t_month": 2.5, "pos_years": 0.7}, pf)] == [True] * 4
    assert not verdict({"mean_abn": 0.01, "t_month": 2.5, "pos_years": 0.7}, pf)[0][1]


def test_portfolio_caps_slots_and_compounds():
    qqq = _px("2015-01-01", 300, np.full(300, 100.0), np.full(300, 100.0))
    d = qqq.index
    px = _px("2015-01-01", 300, np.full(300, 10.0), np.full(300, 10.0))
    rows = [{"ticker": f"T{i}", "signal": d[5], "entry": d[6], "exit": d[6 + 62], "ret_63": 0.10, "cost": 0.0}
            for i in range(12)]
    ev = pd.DataFrame(rows)
    pf = portfolio(ev, {f"T{i}": px for i in range(12)}, qqq, d[0], d[200])
    assert pf["taken"] == 10 and pf["skipped"] == 2
    assert pf["total"] == pytest.approx(0.10, abs=1e-9)          # fully invested in 10 slots, each +10%
    assert pf["qqq_total"] == pytest.approx(0.0)


def test_parse_quarter_filters_codes_amendments_and_10pct_owners(tmp_path):
    sub = ("ACCESSION_NUMBER\tFILING_DATE\tDOCUMENT_TYPE\tISSUERCIK\tISSUERTRADINGSYMBOL\n"
           "A1\t05-MAR-2015\t4\t111\tXYZ\nA2\t05-MAR-2015\t4/A\t111\tXYZ\nA3\t06-MAR-2015\t4\t111\tXYZ\n"
           "A4\t06-MAR-2015\t4\t111\tXYZ\n")
    own = ("ACCESSION_NUMBER\tRPTOWNERCIK\tRPTOWNER_RELATIONSHIP\n"
           "A1\t900\tDirector\nA2\t900\tDirector\nA3\t901\tOfficer\nA3\t950\tTenPercentOwner\nA4\t902\tOther\n")
    tr = ("ACCESSION_NUMBER\tNONDERIV_TRANS_SK\tSECURITY_TITLE\tTRANS_DATE\tTRANS_CODE\tTRANS_SHARES\t"
          "TRANS_PRICEPERSHARE\tTRANS_ACQUIRED_DISP_CD\n"
          "A1\t1\tCommon\t03-MAR-2015\tP\t1000\t50\tA\nA1\t2\tCommon\t03-MAR-2015\tS\t10\t50\tD\n"
          "A2\t3\tCommon\t03-MAR-2015\tP\t1000\t50\tA\nA3\t4\tCommon\t04-MAR-2015\tP\t500\t40\tA\n"
          "A4\t5\tCommon\t04-MAR-2015\tP\t500\t40\tA\n")
    zp = tmp_path / "2015q1_form345.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("SUBMISSION.tsv", sub)
        z.writestr("REPORTINGOWNER.tsv", own)
        z.writestr("NONDERIV_TRANS.tsv", tr)
    df = parse_quarter(zp)
    assert list(df["accession"]) == ["A1"]                      # sale, amendment, 10%-owner filing, "Other" dropped
    assert df["value"].iloc[0] == 50_000 and df["filed"].iloc[0] == pd.Timestamp("2015-03-05")


def test_shares_at_and_quarters():
    h = pd.DataFrame({"filed": pd.to_datetime(["2012-03-01", "2013-03-01"]), "shares": [1e6, 2e6]})
    assert shares_at(h, pd.Timestamp("2012-06-01")) == 1e6
    assert shares_at(h, pd.Timestamp("2010-06-01")) == 1e6      # pre-XBRL: earliest figure within 3 years
    assert np.isnan(shares_at(h, pd.Timestamp("2008-06-01")))
    from datetime import date
    q = quarters(today=date(2026, 12, 15))
    assert q[0] == "2006q1" and q[-1] == "2026q3"
