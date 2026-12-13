"""Momentum swing backtest v1 (long only, daily bars).

Rules, all decided at day t's close and acted on at day t+1:
  Market filter : SPY close > its 200-day SMA, otherwise no new entries.
  Liquidity     : close >= min_price and 20-day avg dollar volume >= min_dollar_vol.
  Trend         : close > 50 SMA > 200 SMA.
  Trigger       : close breaks above the prior 20-day high.
  Ranking       : candidates sorted by 6-month momentum (skip last week); best first.
  Entry         : next day's open (+ slippage).
  Initial stop  : entry - stop_atr * ATR(14).
  Trailing stop : highest close since entry - trail_atr * ATR(14); never moves down.
  Time stop     : after time_stop_days, exit if the trade is up less than 1 ATR.
  Stop fills    : if the next open gaps below the stop, fill at the open; else at the stop.
  Sizing        : risk risk_per_trade of equity between entry and stop,
                  capped at max_position_pct of equity and available cash; max_positions open.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import indicators as ind


@dataclass
class Config:
    start_equity: float = 10_000.0
    risk_per_trade: float = 0.03      # fraction of equity risked per trade (aggressive)
    max_position_pct: float = 0.30    # cap on any one position
    max_positions: int = 5
    stop_atr: float = 2.0
    trail_atr: float = 3.0
    time_stop_days: int = 10
    breakout_days: int = 20
    mom_lookback: int = 126
    mom_skip: int = 5
    min_price: float = 5.0
    min_dollar_vol: float = 20e6
    slippage_bps: float = 10.0        # per side
    market: str = "SPY"
    use_market_filter: bool = True
    # Setup selection: "breakout" (v1), "rsi_pullback", "rsi_volume", "ma_cross"
    setup: str = "breakout"
    rsi_len: int = 2
    rsi_entry: float = 10.0       # rsi_pullback: buy when RSI below this; rsi_volume: RSI crosses up through it
    rsi_exit: float = 70.0        # exit when RSI closes above this (mean-reversion setups)
    exit_sma: int = 5             # rsi_pullback: also exit when close > this SMA (0 = off)
    trend_sma: int = 200          # mean-reversion setups only buy above this SMA (0 = off)
    fast_sma: int = 9
    slow_sma: int = 20
    vol_mult: float = 1.5         # volume must be >= vol_mult x 20-day average (rsi_volume, ma_cross)
    max_hold: int = 0             # exit after this many days no matter what (0 = off)
    # Episodic pivot / generic options
    gap_pct: float = 0.08         # episodic_pivot: open gaps up at least this much
    gap_vol_mult: float = 2.0     # episodic_pivot: day volume >= this x 20-day average
    entry_mode: str = "open"      # "open" = next open; "stop_high" = buy stop above signal day's high (1 day)
    stop_mode: str = "atr"        # "atr" = entry - stop_atr x ATR; "signal_low" = signal day's low
    exit_ma: int = 0              # exit when close < this SMA (0 = off)
    partial_days: int = 0         # sell partial_frac after this many days (0 = off)
    partial_frac: float = 0.33
    breakeven_after_partial: bool = True


@dataclass
class Position:
    ticker: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: int
    stop: float
    atr_at_entry: float
    highest_close: float
    days_held: int = 0
    risk_per_share: float = 0.0
    partial_done: bool = False


@dataclass
class Result:
    equity: pd.Series
    trades: pd.DataFrame
    config: Config = field(repr=False)


def _prepare(prices: dict[str, pd.DataFrame], cfg: Config) -> dict[str, pd.DataFrame]:
    out = {}
    for t, df in prices.items():
        d = df.copy()
        c = d["Close"]
        d["sma50"] = ind.sma(c, 50)
        d["sma200"] = ind.sma(c, 200)
        d["atr"] = ind.atr(d, 14)
        d["mom"] = ind.momentum(c, cfg.mom_lookback, cfg.mom_skip)
        d["hi"] = ind.prior_high(c, cfg.breakout_days)
        d["prev_atr"] = d["atr"].shift(1)
        d["prev_close"] = c.shift(1)
        d["prev_high"] = d["High"].shift(1)
        d["prev_low"] = d["Low"].shift(1)
        d["dvol"] = (c * d["Volume"]).rolling(20, min_periods=20).mean()
        liquid = (c >= cfg.min_price) & (d["dvol"] >= cfg.min_dollar_vol)
        trend_ok = c > ind.sma(c, cfg.trend_sma) if cfg.trend_sma else pd.Series(True, index=c.index)
        vol_ok = d["Volume"] >= cfg.vol_mult * d["Volume"].rolling(20, min_periods=20).mean().shift(1)
        r = ind.rsi(c, cfg.rsi_len)
        d["rsi"] = r
        exit_sig = pd.Series(False, index=c.index)
        if cfg.setup == "breakout":
            entry = (c > d["hi"]) & (c > d["sma50"]) & (d["sma50"] > d["sma200"])
            d["rank"] = d["mom"]
        elif cfg.setup == "rsi_pullback":
            # Buy a short-term oversold dip inside a long-term uptrend.
            entry = trend_ok & (r < cfg.rsi_entry)
            exit_sig = r > cfg.rsi_exit
            if cfg.exit_sma:
                exit_sig |= c > ind.sma(c, cfg.exit_sma)
            d["rank"] = -r
        elif cfg.setup == "rsi_volume":
            # RSI crosses back up through the oversold line on above-average volume.
            entry = trend_ok & (r > cfg.rsi_entry) & (r.shift(1) <= cfg.rsi_entry) & vol_ok
            exit_sig = r > cfg.rsi_exit
            d["rank"] = d["Volume"] / d["Volume"].rolling(20, min_periods=20).mean()
        elif cfg.setup == "episodic_pivot":
            # Big gap up on a catalyst-sized volume surge that holds into the close.
            gap = d["Open"] / c.shift(1) - 1
            avg_vol = d["Volume"].rolling(20, min_periods=20).mean().shift(1)
            rng = (d["High"] - d["Low"]).replace(0, np.nan)
            entry = (trend_ok & (gap >= cfg.gap_pct) & (d["Volume"] >= cfg.gap_vol_mult * avg_vol)
                     & ((c - d["Low"]) / rng >= 0.5))
            d["rank"] = gap * (d["Volume"] / avg_vol)
        elif cfg.setup == "ma_cross":
            # Fast SMA crosses above slow SMA on above-average volume; exit on the cross back down.
            f, sl = ind.sma(c, cfg.fast_sma), ind.sma(c, cfg.slow_sma)
            entry = trend_ok & (f > sl) & (f.shift(1) <= sl.shift(1)) & vol_ok
            exit_sig = f < sl
            d["rank"] = d["mom"]
        else:
            raise ValueError(f"unknown setup {cfg.setup}")
        if cfg.exit_ma:
            exit_sig = exit_sig | (c < ind.sma(c, cfg.exit_ma))
        d["signal"] = entry & liquid
        d["exit_sig"] = exit_sig
        out[t] = d
    return out


def run_backtest(prices: dict[str, pd.DataFrame], cfg: Config | None = None) -> Result:
    cfg = cfg or Config()
    data = _prepare(prices, cfg)
    if cfg.market not in data:
        raise ValueError(f"market ticker {cfg.market} must be in prices")
    mkt = data[cfg.market]
    regime_ok = (mkt["Close"] > mkt["sma200"]) if cfg.use_market_filter else pd.Series(True, index=mkt.index)

    tradables = [t for t in data if t != cfg.market]
    dates = mkt.index
    sig_panel = pd.DataFrame({t: data[t]["signal"] for t in tradables}).reindex(dates).fillna(False).astype(bool)
    rank_panel = pd.DataFrame({t: data[t]["rank"] for t in tradables}).reindex(dates)
    slip = cfg.slippage_bps / 10_000

    cash = cfg.start_equity
    positions: dict[str, Position] = {}
    pending_entries: list[str] = []
    pending_exits: dict[str, str] = {}   # ticker -> reason, executed at next open
    pending_partials: set[str] = set()
    trades, equity_curve = [], []

    def close_trade(p: Position, date, price, reason, shares: int | None = None):
        nonlocal cash
        n = p.shares if shares is None else shares
        fill = price * (1 - slip)
        cash += n * fill
        rps = p.risk_per_share or cfg.stop_atr * p.atr_at_entry
        trades.append({
            "ticker": p.ticker, "entry_date": p.entry_date, "exit_date": date,
            "entry": p.entry_price, "exit": fill, "shares": n,
            "pnl": n * (fill - p.entry_price),
            "ret": fill / p.entry_price - 1,
            "r_multiple": (fill - p.entry_price) / rps if rps > 0 else np.nan,
            "days": p.days_held, "reason": reason,
        })

    for i, date in enumerate(dates):
        # 1) Open: execute exits queued yesterday, then stop checks, then entries.
        for t, reason in list(pending_exits.items()):
            if t in positions and date in data[t].index:
                close_trade(positions.pop(t), date, data[t].at[date, "Open"], reason)
        pending_exits.clear()
        for t in pending_partials:
            p = positions.get(t)
            if p and date in data[t].index:
                n = int(p.shares * cfg.partial_frac)
                if 0 < n < p.shares:
                    close_trade(p, date, data[t].at[date, "Open"], "partial", shares=n)
                    p.shares -= n
                    if cfg.breakeven_after_partial:
                        p.stop = max(p.stop, p.entry_price)
                p.partial_done = True
        pending_partials.clear()

        for t, p in list(positions.items()):
            if date not in data[t].index:
                continue
            row = data[t].loc[date]
            if row["Open"] <= p.stop:
                close_trade(positions.pop(t), date, row["Open"], "stop_gap")
            elif row["Low"] <= p.stop:
                close_trade(positions.pop(t), date, p.stop, "stop")

        equity_open = cash + sum(
            p.shares * data[t].at[date, "Open"] for t, p in positions.items() if date in data[t].index
        )
        for t in pending_entries:
            if len(positions) >= cfg.max_positions or t in positions or date not in data[t].index:
                continue
            row = data[t].loc[date]
            a = row["prev_atr"]
            if not np.isfinite(a) or a <= 0:
                continue
            if cfg.entry_mode == "stop_high":
                trigger = row["prev_high"]
                if not np.isfinite(trigger) or row["High"] < trigger:
                    continue                       # buy stop never triggered; order expires
                entry = max(row["Open"], trigger) * (1 + slip)
            else:
                entry = row["Open"] * (1 + slip)
            stop = row["prev_low"] if cfg.stop_mode == "signal_low" else entry - cfg.stop_atr * a
            if not np.isfinite(stop) or stop <= 0 or stop >= entry:
                continue
            shares = int((equity_open * cfg.risk_per_trade) / (entry - stop))
            shares = min(shares, int(equity_open * cfg.max_position_pct / entry), int(cash / entry))
            if shares <= 0:
                continue
            cash -= shares * entry
            positions[t] = Position(t, date, entry, shares, stop, a, row["prev_close"],
                                    risk_per_share=entry - stop)
            # Conservative: if the entry day's low reaches the stop, assume it was hit after the fill.
            if row["Low"] <= stop:
                close_trade(positions.pop(t), date, stop, "stop_entry_day")
        pending_entries = []

        # 2) Close: update trailing stops, time stops, mark to market, find new signals.
        for t, p in positions.items():
            if date not in data[t].index:
                continue
            row = data[t].loc[date]
            p.days_held += 1
            p.highest_close = max(p.highest_close, row["Close"])
            if cfg.trail_atr > 0 and np.isfinite(row["atr"]):
                p.stop = max(p.stop, p.highest_close - cfg.trail_atr * row["atr"])
            if cfg.partial_days and not p.partial_done and p.days_held >= cfg.partial_days:
                pending_partials.add(t)
            if bool(row["exit_sig"]):
                pending_exits[t] = "exit_signal"
            elif cfg.max_hold and p.days_held >= cfg.max_hold:
                pending_exits[t] = "max_hold"
            elif p.days_held >= cfg.time_stop_days and row["Close"] < p.entry_price + p.atr_at_entry:
                pending_exits[t] = "time_stop"

        equity = cash + sum(
            p.shares * data[t].at[date, "Close"] for t, p in positions.items() if date in data[t].index
        )
        equity_curve.append((date, equity))

        if bool(regime_ok.get(date, False)):
            sig_row = sig_panel.loc[date]
            hits = sig_row.index[sig_row.to_numpy()]
            cands = [
                (rank_panel.at[date, t], t) for t in hits if t not in positions
            ]
            cands = [(-np.inf if pd.isna(k) else k, t) for k, t in cands]
            cands.sort(reverse=True)
            slots = cfg.max_positions - len(positions) + len(pending_exits)
            pending_entries = [t for _, t in cands[: max(slots, 0)]]

    last = dates[-1]
    for t, p in list(positions.items()):
        close_trade(p, last, data[t]["Close"].iloc[-1], "end_of_test")

    eq = pd.Series(dict(equity_curve), name="equity")
    return Result(eq, pd.DataFrame(trades), cfg)


def metrics(equity: pd.Series, trades: pd.DataFrame | None = None) -> dict:
    eq = equity.dropna()
    if len(eq) < 2:
        return {}
    rets = eq.pct_change().dropna()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    dd = eq / eq.cummax() - 1
    m = {
        "start": eq.index[0].date(), "end": eq.index[-1].date(),
        "total_return": eq.iloc[-1] / eq.iloc[0] - 1,
        "cagr": (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1 if years > 0 else np.nan,
        "max_drawdown": dd.min(),
        "sharpe": rets.mean() / rets.std() * np.sqrt(252) if rets.std() > 0 else np.nan,
    }
    if trades is not None and len(trades):
        wins, losses = trades[trades.pnl > 0], trades[trades.pnl <= 0]
        m.update({
            "trades": len(trades),
            "win_rate": len(wins) / len(trades),
            "avg_win": wins.ret.mean() if len(wins) else 0.0,
            "avg_loss": losses.ret.mean() if len(losses) else 0.0,
            "expectancy_R": trades.r_multiple.mean(),
            "avg_days_held": trades.days.mean(),
        })
    return m
