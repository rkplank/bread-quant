"""Direction log: which side would you take at 9:36? Logged every day, traded or not, then scored.

The radar only predicts how MUCH a name moves. The plan rests on your read of WHICH WAY adding edge
on top. This records that read in under two minutes and grades it against what happened.

At ~9:36 ET (after the first 5-minute bar):
    python direction.py                      # asks L / S / - for each name in tonight's plan (Enter = -)
    python direction.py RH=L BHF=S MU=-      # or type them in one line
L = long, S = short, - = no read (skip). Each call is stamped with the live price, so the score
starts from the moment you called it, not from the open.

After the close (or any later day):
    python direction.py --score
Per call: return from the call price to that day's close and to the 5th session's close, signed by
your side. Baseline: "go with the first few minutes" (long if price at the call is above the open,
short if below). Your read adds edge only if it beats that baseline over 30+ calls.
"""
from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "tracker" / "direction_log.csv"
ET = ZoneInfo("America/New_York")
COLS = ["date", "time", "ticker", "call", "call_price", "note"]
SIDE = {"L": 1, "S": -1, "-": 0}


def plan_names(today: str) -> list[str]:
    """Representatives from tonight's plan file (scout/plan-<date>.md), else the latest radar list."""
    plan = ROOT / "scout" / f"plan-{today}.md"
    if plan.exists():
        names = re.findall(r"^### ([A-Z.\-]+)", plan.read_text(), flags=re.M)
        if names:
            return names
    lists = ROOT / "tracker" / "radar_lists.csv"
    if lists.exists():
        df = pd.read_csv(lists, dtype={"list_date": str})
        df = df[df["list_date"] < today]
        if len(df):
            last = df[df["list_date"] == df["list_date"].max()].sort_values("rank")
            return last.drop_duplicates("group")["ticker"].head(8).tolist() if "group" in last else last["ticker"].head(8).tolist()
    return []


def parse_calls(args: list[str]) -> dict[str, str]:
    out = {}
    for a in args:
        t, _, c = a.partition("=")
        c = c.strip().upper() or "-"
        if c not in SIDE:
            raise SystemExit(f"{a}: use TICKER=L, TICKER=S or TICKER=-")
        out[t.strip().upper()] = c
    return out


def live_prices(tickers: list[str]) -> pd.Series:
    import yfinance as yf
    raw = yf.download(tickers, period="1d", interval="1m", progress=False, auto_adjust=False, group_by="ticker")
    px = {}
    for t in tickers:
        try:
            s = (raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw)["Close"].dropna()
            px[t] = float(s.iloc[-1])
        except (KeyError, IndexError):
            px[t] = np.nan
    return pd.Series(px)


def record(calls: dict[str, str], prices: pd.Series, now: datetime, path: Path = LOG) -> pd.DataFrame:
    """Same day + ticker logged again replaces the earlier call (fix a typo by re-running)."""
    new = pd.DataFrame([{"date": now.strftime("%Y-%m-%d"), "time": now.strftime("%H:%M"), "ticker": t, "call": c,
                         "call_price": prices.get(t, np.nan), "note": ""} for t, c in calls.items()], columns=COLS)
    if path.exists():
        old = pd.read_csv(path, dtype={"date": str})
        old = old[~((old["date"] == new["date"].iat[0]) & old["ticker"].isin(new["ticker"]))]
        new = pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(exist_ok=True)
    new.to_csv(path, index=False)
    return new


def score(log: pd.DataFrame, f: dict[str, pd.DataFrame], hold: int = 5) -> pd.DataFrame:
    """f: wide Open/Close frames (dates x tickers). Adds day / 5-day returns signed by your call and
    by the first-minutes baseline. Rows whose session hasn't closed yet are left blank."""
    o, c = f["Open"], f["Close"]
    rows = []
    for _, r in log.iterrows():
        d, t = pd.Timestamp(r["date"]), r["ticker"]
        if t not in c or d not in c.index or pd.isna(r["call_price"]):
            continue
        i = c.index.get_loc(d)
        px, op = float(r["call_price"]), float(o.at[d, t])
        day = c.at[d, t] / px - 1
        fwd = c[t].iloc[i + hold - 1] / px - 1 if i + hold - 1 < len(c) else np.nan
        side, base = SIDE[r["call"]], int(np.sign(px - op))
        rows.append({**r.to_dict(), "to_close": day, f"to_{hold}d": fwd,
                     "you_close": side * day if side else np.nan, f"you_{hold}d": side * fwd if side else np.nan,
                     "base_close": base * day if base else np.nan,
                     f"base_{hold}d": base * fwd if base and pd.notna(fwd) else np.nan})
    return pd.DataFrame(rows)


def report(sc: pd.DataFrame, hold: int = 5) -> str:
    called = sc[sc["call"] != "-"]
    lines = [f"Logged {len(sc)} name-days: {len(called)} with a call, {len(sc) - len(called)} skipped."]
    if called.empty:
        return "\n".join(lines)
    for h, lab in (("close", "to the close"), (f"{hold}d", f"to day {hold}")):
        y, b = called[f"you_{h}"].dropna(), called.loc[called[f"you_{h}"].notna(), f"base_{h}"]
        if y.empty:
            continue
        lines.append(f"{lab:>12}: you right {(y > 0).mean():.0%}, avg {y.mean():+.2%} per call | "
                     f"baseline right {(b.dropna() > 0).mean():.0%}, avg {b.mean():+.2%}  (n = {len(y)})")
    lines.append("Judge after 30+ calls. Under ~55% right, or not beating the baseline, means the read isn't adding edge yet.")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("calls", nargs="*", help="TICKER=L / TICKER=S / TICKER=-")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()

    if a.score:
        if not LOG.exists():
            print("No calls logged yet. At 9:36:  python direction.py")
            return
        import yfinance as yf

        from in_play import batched
        log = pd.read_csv(LOG, dtype={"date": str})
        bars = batched(yf, sorted(log["ticker"].unique()), period="3mo", interval="1d")
        f = {k: pd.DataFrame({t: d[k] for t, d in bars.items()}) for k in ("Open", "Close")}
        f = {k: v.set_axis(pd.to_datetime(v.index).tz_localize(None).normalize()) for k, v in f.items()}
        sc = score(log, f)
        if sc.empty:
            print("Nothing to score yet.")
            return
        pd.set_option("display.width", 200)
        show = sc[["date", "time", "ticker", "call", "call_price", "to_close", "to_5d", "you_close", "you_5d"]]
        print(show.to_string(index=False, na_rep="", formatters={k: "{:+.1%}".format for k in
                                                               ("to_close", "to_5d", "you_close", "you_5d")}))
        print("\n" + report(sc))
        return

    now = datetime.now(ET)
    calls = parse_calls(a.calls)
    if not calls:
        names = plan_names(now.strftime("%Y-%m-%d"))
        if not names:
            raise SystemExit("No plan names found. Give them directly: python direction.py RH=L MU=S")
        print("Your side at this moment: L = long, S = short, Enter = no read.")
        for t in names:
            c = input(f"  {t}: ").strip().upper() or "-"
            calls[t] = c if c in SIDE else "-"
    if (now.hour, now.minute) < (9, 35):
        print("Note: before 9:35 ET. The call price will be pre-market or yesterday's close.")
    px = live_prices(list(calls))
    record(calls, px, now)
    print(f"Logged {len(calls)} calls at {now:%H:%M} ET to tracker/{LOG.name}: "
          + ", ".join(f"{t} {c} @ {px.get(t, np.nan):.2f}" for t, c in calls.items()))


if __name__ == "__main__":
    main()
