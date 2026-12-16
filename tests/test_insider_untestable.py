import numpy as np
import pandas as pd
import pytest

from bread import tiingo
from insider_untestable import (allocate, pick, bootstrap, draw_sample, insider_price, mixture, outcome_lastprice,
                                price_sample, validate)


def _px(start, n, close, raw=None, vol=1e6):
    idx = pd.bdate_range(start, periods=n)
    close = np.asarray(close, float)
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": vol,
                         "RawClose": close if raw is None else raw, "RawVolume": vol}, index=idx)


def test_allocate_and_stratified_sample_are_reproducible():
    k = allocate(pd.Series({2006: 100, 2007: 300, 2008: 5}), 50)
    assert k.sum() == 50 and k[2007] > k[2006] > k[2008] >= 0
    days = pd.bdate_range("2006-01-01", "2017-12-31")
    rng = np.random.default_rng(0)
    pop = pd.DataFrame({"signal": pd.to_datetime(rng.choice(days, 3000)), "issuer_cik": np.arange(3000)})
    a, b = draw_sample(pop, 450, 7), draw_sample(pop, 450, 7)
    assert len(a) == 450 and a["issuer_cik"].is_unique
    assert a["issuer_cik"].tolist() == b["issuer_cik"].tolist()          # same seed, same sample, same order
    share = a["signal"].dt.year.value_counts(normalize=True).sort_index()
    pshare = pop["signal"].dt.year.value_counts(normalize=True).sort_index()
    assert (share - pshare).abs().max() < 0.01                           # proportional by year


def test_match_symbol_dates_and_reuse():
    st = pd.DataFrame({"ticker": ["ABC", "ABC", "XYZ", "DUP", "DUP"], "assetType": "Stock", "priceCurrency": "USD",
                       "startDate": pd.to_datetime(["2001-01-01", "2015-01-01", "2001-01-01", "2001-01-01", "2005-01-01"]),
                       "endDate": pd.to_datetime(["2012-06-30", None, "2009-01-01", "2010-01-01", "2011-01-01"])})
    assert tiingo.match_symbol(st, "abc", pd.Timestamp("2010-03-01")) == ("ABC", "ok")       # old listing only
    assert tiingo.match_symbol(st, "ABC", pd.Timestamp("2013-06-01"))[1] == "dates_dont_cover"
    assert tiingo.match_symbol(st, "XYZ", pd.Timestamp("2010-03-01"))[1] == "dates_dont_cover"
    assert tiingo.match_symbol(st, "DUP", pd.Timestamp("2008-03-01"))[1] == "ambiguous"
    assert tiingo.match_symbol(st, "NOPE", pd.Timestamp("2008-03-01"))[1] == "not_listed"
    assert tiingo.match_symbol(st, None, pd.Timestamp("2008-03-01"))[1] == "no_symbol"


def test_validate_against_form4_price():
    px = _px("2010-01-01", 100, np.full(100, 5.0), raw=np.full(100, 20.0))      # adjusted 5, traded at 20
    t = px.index[50]
    assert validate(px, 19.0, t) == "ok"
    assert validate(px, 8.0, t) == "price_mismatch"                    # a different company behind the symbol
    assert validate(px, np.nan, t) == "ok_unchecked"
    assert validate(px, 19.0, pd.Timestamp("2015-01-01")) == "no_history_at_signal"


def test_outcome_lastprice_books_last_close_when_prices_stop():
    bench = _px("2010-01-01", 300, np.full(300, 100.0))
    px = _px("2010-01-01", 80, np.r_[np.full(40, 10.0), np.full(40, 13.0)])  # acquired at +30%, stops day 80
    o = outcome_lastprice(px, bench, px.index[30], 63, 0.005)
    assert o["stopped"] and o["ret"] == pytest.approx(0.30 - 0.01) and o["abn"] == pytest.approx(0.29)
    full = _px("2010-01-01", 300, np.full(300, 10.0))
    o = outcome_lastprice(full, bench, full.index[30], 63, 0.0025)
    assert not o["stopped"] and o["ret"] == pytest.approx(-0.005)


def test_price_sample_statuses():
    bench = _px("2009-01-01", 600, np.full(600, 100.0))
    good = _px("2009-01-01", 600, np.full(600, 10.0))
    penny = _px("2009-01-01", 600, np.full(600, 1.0))
    st = pd.DataFrame({"ticker": ["GOOD", "PNY", "MIS", "NEW"], "assetType": "Stock", "priceCurrency": "USD",
                       "startDate": pd.Timestamp("2000-01-01"), "endDate": pd.NaT})
    raw = {"GOOD": good, "PNY": penny, "MIS": good}
    sig = bench.index[100]

    def tiingo_frame(df):
        return pd.DataFrame({"adjOpen": df["Open"], "adjHigh": df["High"], "adjLow": df["Low"],
                             "adjClose": df["Close"], "adjVolume": df["Volume"], "close": df["RawClose"],
                             "volume": df["Volume"]})

    px_fn = lambda s: tiingo_frame(raw[s]) if s in raw else None
    s = pd.DataFrame({"issuer_cik": [1, 2, 3, 4, 5], "symbol": ["GOOD", "PNY", "MIS", "NEW", "GONE"],
                      "signal": sig, "insider_px": [10.0, 1.0, 30.0, 5.0, 5.0], "insider_trade": sig - pd.Timedelta(days=3),
                      "entry": sig, "exit": sig})
    out = price_sample(s, bench, st, px_fn, lambda c, w: 10e6, lambda c, e, x: False).set_index("symbol")
    assert out.loc["GOOD", "status"] == "priced" and out.loc["GOOD", "abn"] == pytest.approx(-0.01)
    assert out.loc["PNY", "status"] == "screened_out"
    assert out.loc["MIS", "why"] == "price_mismatch"
    assert out.loc["NEW", "status"] == "not_fetched"
    assert out.loc["GONE", "why"] == "not_listed"


def test_mixture_weights_and_bootstrap():
    rng = np.random.default_rng(2)
    days = pd.bdate_range("2006-01-01", "2017-12-31")
    tst = pd.DataFrame({"signal": pd.to_datetime(rng.choice(days, 1700)), "abn_63": rng.normal(0.042, 0.2, 1700)})
    n = 450
    status = np.array(["priced"] * 300 + ["screened_out"] * 100 + ["unpriced"] * 50)
    samp = pd.DataFrame({"signal": pd.to_datetime(rng.choice(days, n)), "status": status,
                         "abn": np.where(status == "priced", rng.normal(-0.05, 0.3, n), np.nan),
                         "stopped": False, "merger": False, "cap": 1e8, "bench": 0.0})
    m = mixture(tst, samp, 7478)                                       # unpriced at zero edge (-1% after costs)
    assert m["p_pass"] == pytest.approx(0.75)
    w = 7478 * 0.75 / (1700 + 7478 * 0.75)
    assert m["w_u"] == pytest.approx(w)
    pr = samp.loc[samp["status"] == "priced", "abn"]
    assert m["mean_u"] == pytest.approx((pr.sum() + 0.75 * 50 * -0.01) / (300 + 0.75 * 50))
    assert m["mean"] == pytest.approx((1 - w) * m["mean_t"] + w * m["mean_u"])
    assert (1 - w) * m["mean_t"] + w * m["breakeven_u"] == pytest.approx(0.02)
    ex = mixture(tst, samp, 7478, unpriced="exclude")
    assert ex["mean_u"] == pytest.approx(pr.mean())
    worse = mixture(tst, samp, 7478, unpriced="delist30")
    assert worse["mean"] < m["mean"]
    bs = bootstrap(tst, samp, 7478, b=200)
    assert bs["lo"] < bs["mean"] < bs["hi"] and bs["se"] > 0


def test_insider_price_value_weighted():
    buys = pd.DataFrame({"issuer_cik": [1, 1, 1, 2], "filed": pd.to_datetime(["2010-01-05", "2010-01-08", "2010-03-01",
                                                                              "2010-01-05"]),
                         "trade_date": pd.to_datetime(["2010-01-04", "2010-01-07", "2010-02-27", "2010-01-04"]),
                         "shares": [100, 300, 1000, 5], "value": [1000, 3600, 50000, 5]})
    p, d = insider_price(buys, 1, pd.Timestamp("2010-01-10"))
    assert p == pytest.approx(4600 / 400) and d == pd.Timestamp("2010-01-07")


def test_fetch_prices_caches_paces_and_respects_budget(tmp_path, monkeypatch):
    import sys
    import types

    monkeypatch.setattr(tiingo, "DIR", tmp_path)
    monkeypatch.setenv("TIINGO_API_KEY", "k")
    monkeypatch.setattr(tiingo.time, "sleep", lambda s: None)
    calls = []

    class R:
        def __init__(self, code, data):
            self.status_code, self._d, self.text = code, data, "" if code == 200 else "not found"

        def json(self):
            return self._d

        def raise_for_status(self):
            pass

    def get(url, params=None, timeout=None):
        calls.append(url)
        if "OLD" in url:
            return R(200, [{"date": "2010-01-04T00:00:00.000Z", "open": 2, "high": 2, "low": 2, "close": 2,
                            "volume": 10, "adjOpen": 1, "adjHigh": 1, "adjLow": 1, "adjClose": 1, "adjVolume": 20}])
        return R(404, {"detail": "not found"})

    monkeypatch.setitem(sys.modules, "requests", types.SimpleNamespace(get=get))
    df = tiingo.fetch_prices("old", budget=2)
    assert len(df) == 1 and tiingo.as_ohlcv(df)["RawClose"].iloc[0] == 2
    assert tiingo.fetch_prices("OLD", budget=2) is not None and len(calls) == 1     # cached: no second request
    assert tiingo.fetch_prices("NOPE", budget=2).empty                              # 404 still uses a symbol
    assert tiingo.cached_prices("NOPE").empty
    with pytest.raises(tiingo.QuotaExceeded):
        tiingo.fetch_prices("THIRD", budget=2)
    assert tiingo.used_this_month() == ["OLD", "NOPE"]


def test_fetch_prices_stops_at_daily_cap(tmp_path, monkeypatch):
    import json
    from datetime import date

    monkeypatch.setattr(tiingo, "DIR", tmp_path)
    monkeypatch.setenv("TIINGO_API_KEY", "k")
    (tmp_path / "_usage.json").write_text(json.dumps({"day": date.today().isoformat(), "day_requests": 995}))
    with pytest.raises(tiingo.QuotaExceeded):
        tiingo.fetch_prices("ANY", budget=490)


def test_final_ticker_and_fallback_candidates():
    assert tiingo.candidates("shld", ["SHLDQ", "SHLD"]) == ["SHLD", "SHLDQ"]
    assert tiingo.candidates("LEH", ["LEHMQ"]) == ["LEH", "LEHQ", "LEHMQ", "LEHM"]
    st = pd.DataFrame({"ticker": ["SHLDQ", "LEH", "LEHMQ"], "assetType": "Stock", "priceCurrency": "USD",
                       "startDate": pd.Timestamp("2004-01-01"), "endDate": pd.to_datetime(["2019-01-01", "2008-09-30",
                                                                                          "2012-01-01"])})
    when = pd.Timestamp("2008-01-15")
    px = _px("2007-06-01", 300, np.full(300, 50.0))
    frame = pd.DataFrame({"adjOpen": px["Open"], "adjHigh": px["High"], "adjLow": px["Low"], "adjClose": px["Close"],
                          "adjVolume": px["Volume"], "close": px["RawClose"], "volume": px["Volume"]})
    row = lambda sym: pd.Series({"symbol": sym, "signal": when, "insider_px": 50.0,
                                 "insider_trade": when - pd.Timedelta(days=2)})
    # SHLD isn't listed; its Q version holds the history
    sym, got, why = pick(st, row("SHLD"), [], lambda s: frame if s == "SHLDQ" else pd.DataFrame())
    assert sym == "SHLDQ" and got is not None and why == "ok,alt_ticker"
    # LEH is listed but empty at Tiingo: fall through to the company's final ticker LEHMQ
    asked = []

    def px_fn(s):
        asked.append(s)
        return frame if s == "LEHMQ" else pd.DataFrame()
    sym, got, why = pick(st, row("LEH"), ["LEHMQ"], px_fn)
    assert sym == "LEHMQ" and asked == ["LEH", "LEHMQ"]
    # not fetched yet: stop at the first candidate that needs a request
    assert pick(st, row("LEH"), ["LEHMQ"], lambda s: None)[2] == "not_fetched"
