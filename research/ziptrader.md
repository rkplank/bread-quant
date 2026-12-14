# ZipTrader (Charlie): what his method actually is, and what we can test

Source: Gemini summaries of his 6 videos from Nov 29 to Dec 13, 2026 (AI chips, the Pelosi trades, post-quantum
cyber, SpaceX, robotics, and the "100 year opportunity" macro video). His picks are in `tracker/picks.csv`
(source = ZipTrader) and get scored against SPY by `score_picks.py`. They are ideas to test, not signals.

## Bottom line

- **He is a long-term growth investor, not a swing trader.** None of his 17 picks has a stop, a target or a
  sell rule. Every number he quotes is a **1-year** forward return (one is 6 months). That doesn't fit the
  brokerage plan (~10-day trades with a price stop) at all. At most it fits the Roth.
- **His backtests are run on the stock he's pitching, after the fact.** For example "TSM death cross: higher
  16 of 19 times", "AMD back to the 200-day: 9 of 13", "MU after -40%: n = 2", "BE: n = 1". A typical stock is
  higher a year later about 67-75% of the time (his own baselines in the cyber video say so), so 16 of 19 is
  barely different from a random day. `zip_rules.py` reruns these rules on the whole S&P 1500. On random
  data, rare one-year signals swing by ±15-30% from noise alone, so his single-ticker stats tell us nothing.
- **To his credit, his own cyber video shows how small the edges are.** Golden cross 83.8% vs 75% base, stretch
  test 71% vs 67%, first dip to the 50-day 71% vs 72% (he calls that one useless). That's honest, and it
  matches FINDINGS.md: simple chart rules are close to noise.
- **His real, repeated idea is fundamental:** buy fast-growing companies (sales up 40%+) that are down 30-50%
  from their record for macro reasons, in stages, and don't sell in a panic. That's a reasonable long-term
  investing view, but it needs point-in-time sales data to test, and our daily price data doesn't have it.
  SEC XBRL "companyfacts" (free, same API family as `bread/earnings.py`) could supply it. That's the one
  ZipTrader rule worth building a real test for.
- **Hype markers:** clickbait titles that don't match the content ("Palantir" is in the title and never
  mentioned; "once in a 100 year opportunity" has no picks), Pelosi copy trading (her filings end Jan 3,
  2027, so it can't be repeated), Musk timelines, and permit filings treated as orders. He does flag most of
  these himself.

## Result (Dec 13 run, S&P 1500, 2012-2026)

None of his chart rules gives a 10-day edge (all within ±1% of a random day). Once each signal is compared
with stocks of similar volatility, most of the 1-year edge disappears. Only "+20% week" (momentum) stays
clearly positive in both periods. Details are in FINDINGS.md.

## His playbook as if/then rules

Testable = can we test it with what we have (daily yfinance bars, `vol_radar.py`, `bread/earnings.py`).

| # | Rule (as close to his words as possible) | Videos | Testable? | How |
|---|---|---|---|---|
| 1 | IF sales growth > ~40% YoY AND price ≥ 30% below record AND sector is AI infrastructure THEN buy (long-term) | Dec 13, 10, 1, Nov 29 | Not yet: needs point-in-time revenue | SEC companyfacts revenue + daily drawdown. **Best candidate.** |
| 2 | IF stock is down ≥ 40-50% from its high THEN dip buy | Dec 13 (MU), Dec 1 (TER, SYM) | **Yes** | `zip_rules.py` → `drawdown_40` |
| 3 | IF 50-day crosses below 200-day (death cross) THEN buy anyway (contrarian) | Dec 13 (TSM) | **Yes** | `death_cross` |
| 4 | IF 50-day crosses above 200-day THEN bullish | Dec 8 | **Yes** | `golden_cross` |
| 5 | IF stock falls back under its 200-day after a big run THEN buy | Dec 13 (AMD) | **Yes** ("big run" = ≥30% above the 200-day in the last 6 months, my choice) | `lose_200_after_run` |
| 6 | IF a stock is ≥ 50% above a rising 200-day THEN still OK to hold, but expect a ~13% dip | Dec 8 | **Yes** | `stretch_50` |
| 7 | IF the 1-week gain is ≥ 20% THEN momentum continues | Dec 8 (PANW) | **Yes** | `week_up_20` |
| 8 | "Always follow the volume": a big up day on 2-3x volume after a selloff = buyers are back | Dec 13, 8, 3 | **Yes** (thresholds mine: +7% on ≥2x 50-day volume, ≥20% off the record) | `vol_rebound` |
| 9 | IF new record close on ≥ 3x 50-day volume THEN breakout is real; back under the old record = fading | Dec 8 (PANW) | **Yes** | `ath_breakout_3x` |
| 10 | IF it gaps down, trades well under a key level and closes near the high on extra volume THEN buyers defend that low | Dec 3 (SPCX) | **Yes** | `reversal_day` |
| 11 | IF Nasdaq 100 is ≥ 15% below its record THEN buy the index | Dec 13 | **Yes**, but only ~5 events since 2012 | `ndx_down_15` (too few to trust) |
| 12 | Key-level closes: TSM > $378.32 = strength; SPCX > $143 = legs, < $124 = not done; PANW must hold $419.91 | Dec 13, 8, 3 | Per-ticker levels. Not a system; usable as manual triggers | Add to scout cards / `scout_check.py` |
| 13 | Don't hold a new position through earnings ("not a fan of gambling through earnings") | Dec 13 (MU) | **Yes** | Earnings dates from `bread/earnings.py`; compare entries just before vs after a report |
| 14 | Enter in 3 stages: a piece now, more on a 10-15% pullback, more near the 200-day | Dec 8, Nov 29, Dec 3 | **Yes**, as a sizing rule on top of any entry | Needs a backtest of the staged entry vs all at once (not built yet) |
| 15 | Earnings yield vs 10-yr Treasury (e.g. MU 20% vs 4.9%) | Dec 13 | Needs EPS guidance | Not with free data |
| 16 | Copy Pelosi's filings on the filing date | Dec 10 | No: needs House PTR data, and the signal ends Jan 3, 2027 | Dead on arrival |
| 17 | Worst November → S&P higher in a year (5 of 8) | Nov 29 | n = 8 since 1950 | Trivia, not a rule |
| 18 | Lockups: well-known unlock dates get front-run (SPCX rallied 35% after the Aug 6 unlock) | Dec 3, Nov 29 | n = 1 here; testable only with an IPO/lockup calendar we don't have | Watch-list item only |
| 19 | No margin, no 3x funds, never 100% cash | Nov 29 | Already our guardrail | Agrees with FINDINGS (3x + filter still -93% DD) |

## Added from the Nov 11-25 videos (6 more summaries)

Same playbook: AI names down 30-80% with growing sales, bought for the long term, no exits. New pieces:

| Rule | Testable? | `zip_rules.py` signal |
|---|---|---|
| "Breathing or breaking": in a downtrend, buy only on a daily **close** back above the last bounce high / a named level (APLD 17.91, MRVL 133.55, VRT 176.73, MU 656.39, NVDA 145.98, SOFI 17.74, RDDT 101.89) | **Yes**, generalized | `swing_reclaim`, `swing_reclaim_up200` |
| Don't buy the capitulation bar (big down day on >=1.75x volume), wait for a reclaim | **Yes** (negative edge = he's right) | `capitulation_bar` |
| VIX first closes >35 -> buy the Nasdaq | **Yes**, few events | `vix_35` |
| 5+ straight down weeks / >=23% under the 200-day / RSI(14) <= 15 -> buy for a year | **Yes** | `down_weeks_5`, `below_200_23`, `rsi_15` |
| Don't buy hyped mega-IPOs (Anthropic) on day 1; wait for lockup dates and a close under the day-1 close | Only with an IPO calendar | Not built |
| Forward P/E below the S&P's, P/(guided EPS x 4) < 3 | Needs EPS guidance | Not with free data |

Result (Dec 13 run): the swing reclaim has no 10-day edge, the capitulation-bar warning isn't supported, and
only VIX >= 35 → QQQ held up (9 events). See FINDINGS.md.

Hype note: two of these videos carried paid promotions (Webull, and OBAI at $34,000 via a media firm). Treat any
ticker inside a sponsor segment as an ad, not a pick.

## His self-reported track record (the "PAST CALL" lines)

When he brings up his own old calls, they're mostly the huge winners: MU from $106 (Jun 2025), NVDA from $38
(May 2023), PLTR from $7 (Sep 2022), AMD from $76 (Apr 2025), TSM from $136 (Mar 2024). The misses come up
less often (RDW -71% from its high, PLAB "early and so far wrong", NVTS -53% from his $18.30 call, Lucid in
2021). That's a sample he picked, so it stays out of the tracker. Only every call in a stretch of videos counts.

## Where he fits the volatility radar

The radar finds the names likely to move; the user picks direction and timing. Charlie's material gives that
second step some structure:

- **His catalyst calendars are a vol-event list.** MU earnings Dec 17, TSM monthly sales ~Jan 10 and earnings
  mid-Jan, AMD at CES Jan 5, BE Q4 report early 2027, the Anthropic lockup waves from Dec 15. Those are the
  days the radar should light up, and they can go straight into the weekly scout.
- **"Follow the volume" is already a radar feature** (`rvol`). His use is directional (a big up day on 2-3x
  volume after a selloff). `vol_rebound` tests whether that direction call holds up across 1,500 stocks.
- **Key-level closes (rule 12) are the direction/timing piece.** Example: TSM shows up on the radar → long
  only after a close above $378.32, stop under the trigger day's low, ~10-day time stop. That fits the
  project's plan-card format. Treat the levels as hypotheses and score them.
- **Earnings blackout (rule 13) is the opposite of what the radar wants.** The radar likes earnings because
  they move stocks. He avoids them because the direction is a coin flip. Worth testing both ways with the
  earnings tool.

## What to run (Windows PowerShell, in the bread-quant folder)

```powershell
.\.venv\Scripts\Activate.ps1
git pull
python zip_rules.py                 # rules 2-11 on the S&P 1500, 2012+, split at 2020
python score_picks.py --source ZipTrader   # his picks vs SPY (needs a few weeks to mean anything)
```

Read `edge_*` (signal's excess over SPY minus a random eligible day's). A rule is only worth keeping if the
edge is positive in BOTH periods, the `edge_bydate` version too. Log the result in FINDINGS.md either way.
