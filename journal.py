"""Trade journal report: your real (or paper) R-multiples, by setup and by discipline.

Log every trade in tracker/trades.csv (one row per entry; fill date_out/fill_out when closed):
    date_in,ticker,account,setup,paper,shares,plan_entry,plan_stop,fill_in,date_out,fill_out,exit_reason,followed_plan,notes
    2026-12-15,CIEN,brokerage,breakout,y,20,151.10,143.00,151.40,2026-12-29,166.20,trail,y,took 1/3 at +2R

paper = y for paper trades this week, n for real money. followed_plan = y/n, honestly.

Usage:  python journal.py [--paper y|n]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PATH = Path(__file__).resolve().parent / "tracker" / "trades.csv"


def report(df: pd.DataFrame) -> str:
    closed = df.dropna(subset=["fill_out"]).copy()
    lines = [f"Trades logged: {len(df)}  (closed {len(closed)}, open {len(df) - len(closed)})"]
    if closed.empty:
        return "\n".join(lines)
    risk = (closed.fill_in - closed.plan_stop).where(lambda r: r > 0)
    closed["R"] = (closed.fill_out - closed.fill_in) / risk
    closed["pnl"] = (closed.fill_out - closed.fill_in) * closed.shares
    closed["slippage_in"] = (closed.fill_in - closed.plan_entry) / risk
    wins = closed[closed.R > 0]
    lines += [
        f"Win rate {len(wins) / len(closed):.0%} | avg R {closed.R.mean():+.2f} | total P&L ${closed.pnl.sum():,.0f}",
        f"Avg winner {wins.R.mean() if len(wins) else 0:+.2f}R | avg loser {closed[closed.R <= 0].R.mean() if len(wins) < len(closed) else 0:+.2f}R",
        f"Entry slippage vs plan: {closed.slippage_in.mean():+.2f}R on average (positive = you paid up)",
        "",
        "By setup:",
        closed.groupby("setup").R.agg(["count", "mean"]).round(2).to_string(),
        "",
        "Followed the plan vs not:",
        closed.groupby("followed_plan").R.agg(["count", "mean"]).round(2).to_string(),
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", choices=["y", "n"], default=None)
    a = ap.parse_args()
    df = pd.read_csv(PATH)
    if a.paper:
        df = df[df.paper.astype(str).str.lower() == a.paper]
    print(report(df))


if __name__ == "__main__":
    main()
