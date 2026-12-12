# Weekly AI scout (brokerage)

Claude produces a watchlist every week. Each idea is a **candidate, not a buy**: you only
trade it if it passes the entry rules below, and every idea gets logged in
`tracker/picks.csv` with `source=Claude`, so the scout gets measured exactly like ZipTrader.

## Where the scout looks (where speed matters less and coverage is thin)

| Signal | Why it can work | Source |
|---|---|---|
| Insider buying clusters (2+ insiders buying with their own money, open market) | Insiders sell for many reasons but buy for one; documented edge, strongest in small caps | SEC Form 4 filings |
| Guidance raises and beat-and-raise quarters in under-covered names | Post-earnings drift: prices adjust slowly, most for low-coverage stocks | Earnings releases, 8-Ks, call transcripts |
| Dated catalysts: FDA PDUFA dates, trial readouts, product launches, index adds | Known date lets you plan entry and exit around it | FDA calendars, company PRs |
| Contract wins / partnerships large relative to company size | A $50M contract is noise for a megacap, huge for a $500M company | 8-Ks, government contract awards |
| Small/mid caps making new 52-week highs on rising volume | Momentum plus attention; fits the trend filter | Price data |
| Picks from ZipTrader and other followed sources | Idea flow, then filtered by the same rules | YouTube, newsletters |

## Hard filters (an idea is dropped if it fails any)

- Price ≥ $3 and 20-day average dollar volume ≥ $5M (you can get in and out).
- No pending reverse split, going-concern warning, or recent toxic financing (death-spiral converts).
- A falsifiable thesis: what has to happen, by when, and what proves it wrong.
- Every factual claim has a source link. No link means it doesn't go on the list.

## Entry and exit rules (from the backtest lessons)

- Enter only when the trend agrees: price above the 50-day SMA, or a breakout of a base.
- Initial stop at 2 x ATR(14) below entry, or below the base low, whichever is tighter.
- Trailing stop at 3 x ATR below the highest close. **No fixed 10-day time stop.** v1 showed that cutting
  winners early kills the edge. Instead: exit if the catalyst passes and the thesis didn't play out.
- Size: max 30% of the brokerage per position, 3-5 positions.
- Options alternative (Tier 1): a call 60+ days out at ~0.65 delta, sized so the premium is ≤ 5% of the account.

## Scorecard

After 20+ logged ideas, `python score_picks.py --source Claude` shows whether the scout beats SPY
at 5/20/60/120 days. If it doesn't after ~40 ideas, we change the approach or drop it.
