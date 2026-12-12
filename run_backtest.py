"""Run the momentum swing backtest and compare it with buying and holding SPY.

Usage:
    python run_backtest.py                      # default universe, 2012 to today
    python run_backtest.py --risk 0.02 --max-positions 4
    python run_backtest.py --tickers PLTR NVDA SENS --start 2018-01-01
    python run_backtest.py --refresh            # re-download prices

Results are split at --split-date: tune ideas on the in-sample years only and
treat the out-of-sample years as the honest test. If you keep changing rules
until the out-of-sample number looks good, it stops being out-of-sample.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from bread.backtest import Config, metrics, run_backtest
from bread.data import load_prices

# Liquid growth / momentum names and sector ETFs. Survivorship bias: these are
# today's survivors, chosen with hindsight. Treat results as optimistic.
DEFAULT_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AMD", "AVGO", "NFLX",
    "CRM", "ADBE", "NOW", "SHOP", "PLTR", "SNOW", "CRWD", "PANW", "NET", "DDOG",
    "MDB", "ZS", "UBER", "ABNB", "COIN", "XYZ", "PYPL", "ROKU", "TTD", "ENPH",
    "MU", "SMCI", "ARM", "MRVL", "ANET", "LLY", "NVO", "ISRG", "DXCM", "VRTX",
    "CELH", "DKNG", "RBLX", "SOFI", "HOOD", "AFRM", "IONQ", "RKLB", "MSTR", "APP",
    "QQQ", "SMH", "XBI", "ARKK", "IWM", "XLE", "XLF", "GLD",
]

RESULTS = Path(__file__).resolve().parent / "results"


def fmt(m: dict) -> str:
    pct = {"total_return", "cagr", "max_drawdown", "win_rate", "avg_win", "avg_loss"}
    lines = []
    for k, v in m.items():
        if k in pct:
            lines.append(f"  {k:<15} {v:>9.1%}")
        elif isinstance(v, float):
            lines.append(f"  {k:<15} {v:>9.2f}")
        else:
            lines.append(f"  {k:<15} {v!s:>9}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*", default=DEFAULT_UNIVERSE)
    ap.add_argument("--start", default="2012-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--split-date", default="2020-01-01")
    ap.add_argument("--equity", type=float, default=10_000)
    ap.add_argument("--risk", type=float, default=0.03)
    ap.add_argument("--max-positions", type=int, default=5)
    ap.add_argument("--max-position-pct", type=float, default=0.30)
    ap.add_argument("--time-stop", type=int, default=10)
    ap.add_argument("--no-market-filter", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()

    cfg = Config(
        start_equity=a.equity, risk_per_trade=a.risk, max_positions=a.max_positions,
        max_position_pct=a.max_position_pct, time_stop_days=a.time_stop,
        use_market_filter=not a.no_market_filter,
    )
    tickers = sorted(set(a.tickers) | {cfg.market})
    prices = load_prices(tickers, start=a.start, end=a.end, refresh=a.refresh)
    print(f"Loaded {len(prices)} of {len(tickers)} tickers")

    res = run_backtest(prices, cfg)
    eq, tr = res.equity, res.trades
    spy = prices[cfg.market]["Close"].reindex(eq.index).ffill()
    spy_eq = spy / spy.iloc[0] * cfg.start_equity

    split = pd.Timestamp(a.split_date)
    for label, mask in [("FULL PERIOD", slice(None)), ("IN-SAMPLE", eq.index < split), ("OUT-OF-SAMPLE", eq.index >= split)]:
        e = eq[mask]
        if len(e) < 2:
            continue
        t = tr[(tr.exit_date >= e.index[0]) & (tr.exit_date <= e.index[-1])] if len(tr) else tr
        s = spy_eq[mask]
        print(f"\n=== {label} ===\nStrategy:\n{fmt(metrics(e, t))}\nSPY buy & hold:\n{fmt(metrics(s))}")

    if len(tr):
        print("\nExit reasons:\n" + tr.reason.value_counts().to_string())
        print("\nP&L by ticker (top/bottom 5):")
        by = tr.groupby("ticker").pnl.sum().sort_values()
        shown = by if len(by) <= 10 else pd.concat([by.tail(5), by.head(5)])
        print(shown.round(0).to_string())

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame({"strategy": eq, "spy": spy_eq}).to_csv(RESULTS / "equity.csv")
    tr.to_csv(RESULTS / "trades.csv", index=False)
    try:
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, height_ratios=[3, 1])
        ax1.plot(eq, label="Strategy"); ax1.plot(spy_eq, label="SPY", alpha=0.7)
        ax1.axvline(split, color="grey", ls="--", lw=1); ax1.set_yscale("log"); ax1.legend()
        ax1.set_title("Momentum swing v1 vs SPY (log scale; dashed line = out-of-sample start)")
        ax2.fill_between(eq.index, eq / eq.cummax() - 1, 0, alpha=0.5); ax2.set_ylabel("Drawdown")
        fig.tight_layout(); fig.savefig(RESULTS / "equity.png", dpi=120)
        print("\nSaved results/equity.png, equity.csv, trades.csv")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
