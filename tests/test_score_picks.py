import numpy as np
import pandas as pd

from score_picks import score


def test_excess_vs_each_benchmark():
    idx = pd.bdate_range("2026-06-01", periods=150)
    mk = lambda a: pd.DataFrame({"Open": a, "High": a, "Low": a, "Close": a, "Volume": 1}, index=idx)
    prices = {"SPY": mk(np.linspace(100, 105, 150)), "SMH": mk(np.linspace(100, 130, 150)),
              "X": mk(np.linspace(10, 12, 150))}
    picks = pd.DataFrame([("2026-06-05", "X", "ZipTrader", "long", "MAIN t", "u")],
                         columns=["date", "ticker", "source", "direction", "thesis", "link"])
    s = score(picks, prices, ["SPY", "SMH"])
    assert s.loc[0, "tag"] == "MAIN"
    assert s.loc[0, "vs_spy_60d"] > 0 > s.loc[0, "vs_smh_60d"]
