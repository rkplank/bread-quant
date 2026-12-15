# bread-quant

A personal, rules-based swing trading model. It produces signals and backtests.
**You place every trade yourself** in Fidelity Trader+.

## Setup (VS Code)

**Windows (PowerShell):**

```powershell
cd $HOME\Documents
git clone https://github.com/rkplank/bread-quant
cd bread-quant
python -m venv .venv
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   # one time, if activation is blocked
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q                # mechanics tests on fake data, no internet needed
python run_backtest.py             # downloads ~10 years of daily prices, then runs
```

**Mac / Linux:** same steps, but activate with `source .venv/bin/activate`.

Outputs go to `results/` (`equity.png`, `equity.csv`, `trades.csv`). Price data is
cached in `data_cache/`; add `--refresh` to re-download.

## Strategy v1: momentum swing

Every rule is decided at the close, and you act on it at the next day's open.

| Step | Rule |
|---|---|
| Market filter | Only open new trades when SPY is above its 200-day average |
| Liquidity | Price ≥ $5, 20-day avg dollar volume ≥ $20M |
| Trend | Close > 50-day SMA > 200-day SMA |
| Trigger | Close breaks above the prior 20-day high |
| Ranking | Strongest 6-month momentum first (skipping the last week) |
| Initial stop | Entry − 2 × ATR(14) |
| Trailing stop | Highest close since entry − 3 × ATR, only ever moves up |
| Time stop | After 10 trading days, sell if the trade isn't up at least 1 ATR |
| Sizing | Risk 3% of equity between entry and stop, max 30% of equity per position, max 5 positions |
| Costs | 0.10% slippage each way |

Try variations from the command line, for example:

```bash
python run_backtest.py --risk 0.02 --max-positions 4 --time-stop 15
python run_backtest.py --tickers PLTR NVDA AMD SENS --start 2018-01-01
python run_backtest.py --no-market-filter
```

## How to read results honestly

- **In-sample vs out-of-sample.** Results are split at `--split-date` (2020-01-01 by default).
  Tune rules by looking at in-sample results only. The out-of-sample block is the real test,
  and it only works once. If you keep tweaking until it looks good, it's no longer out-of-sample.
- **Survivorship bias.** Yahoo data and the default ticker list only include stocks that still
  exist and did well enough to be famous. Real results will be worse. A survivorship-free data
  source (Norgate, Sharadar) is the upgrade if this ever runs real money.
- **What matters most:** max drawdown (can you live through it?), expectancy in R
  (average gain per trade in units of risk; anything above about 0.2R after costs is good),
  and the number of trades (fewer than ~100 is mostly noise).
- **Beat SPY on a risk-adjusted basis**, not just total return. If a strategy has twice
  SPY's drawdown for the same return, it's a worse deal.

## ETF rotation (Roth)

`python run_rotation.py` backtests a monthly ETF momentum rotation over US sectors,
small caps, international, bonds, gold and cash (BIL), tests 32 setting combinations, and prints
**the current signal**: which ETFs the rule would hold right now. In-sample is 2007-2019,
which includes the 2008 crash. Use `--top-n 1` for the most concentrated version and
`--no-grid` to skip the robustness grid.

## RSI / moving-average / volume setups

`python run_setups.py` compares classic setups on broad ETFs (fair test) and the growth stock
list (optimistic, also shown minus its top 5 winners): RSI(2) pullback, RSI(14) pullback,
RSI(14) cross-up with volume, 9/20 SMA cross with volume, and the v1 breakout without a time stop.
Plug in your own numbers, e.g.
`python run_setups.py --setup rsi_volume --rsi-len 14 --rsi-entry 30 --vol-mult 2`.

## Trend-filtered leverage (Roth engine candidate)

`python run_trend_leverage.py` holds QQQ, 2x or 3x Nasdaq exposure only while QQQ is above its
200-day SMA, else IEF. Leverage is rebuilt synthetically from QQQ so the test includes the
2000-2002 crash. Includes a robustness grid and the current signal.

## What the radar models (and what it doesn't)

Decided 2026-12-15. The radar forecasts the **size** of moves (tomorrow, 5 and 10 days) with an honest
uncertainty band, and **how fast a shock fades**. It does not forecast direction, and no model effort goes
there: volatility clusters and is forecastable; returns mostly aren't, and every direction rule tested here
failed out of sample. Direction is the user's job, and `direction.py` measures whether his read adds edge.

## Daily routine (radar days)

| When (ET) | Do |
|---|---|
| Evening, after the close | `python vol_radar.py --log-iv 100` (with SEC_USER_AGENT set). It prints the list, then a **watch view**: lookalike names grouped (60-day return correlation >= 0.5, one representative per group) and earnings-tonight names set apart as watch-only gap names. It writes `scout/plan-<date>.md`. |
| Evening, if the list has names in progress | `python vol_decay.py --live` (or `--tickers RH BHF`): expected daily range for the next 10 sessions after a recent shock, so later days' stops aren't sized off the day-1 number. |
| Before bed | In the plan file, fill in **BIAS** and **INVALIDATION** for every name: the price or event that proves it wrong. No written invalidation = no trade. |
| 9:15 | Pre-market refresh: news for every plan name in Fidelity, pre-market gap vs expected range. Cross out anything with news you can't explain. |
| 9:36 | `python in_play.py --watch <names>`, then `python direction.py` (L / S / Enter for each name, under 2 minutes, **even on days you don't trade**). |
| After 4:15 | `python radar_score.py` (did the list move? is the forecast band honest?), `python direction.py --score` (was your side right?), `python journal.py --paper y`. |

## This week's tools

- `python concentration.py` and `python concentration.py --sens-return 0.40`: SENS risk profile,
  Kelly sizing, and simulated 5-year outcomes for 90% / 50% / 25% / 10% SENS vs QQQ.
- `python run_setups.py --universe sp1500 --only episodic`: catalyst gap-up (episodic pivot)
  backtest on ~1,500 S&P 1500 stocks. First run downloads data for several minutes.
- `python orb_test.py`: stocks-in-play opening-range breakout on the last ~60 days of 5-minute bars
  (S&P 1500), with and without costs. First run downloads intraday data (~5-10 min).
- `python in_play.py --account 15000 --risk 0.01`: run after 9:36 AM ET. Today's stocks in play with
  entry, stops and size; logs signals to `tracker/orb_signals.csv` for paper trading.
- `python in_play.py --watch RH BHF ...`: morning levels for just your watchlist (OR, VWAP, vs SPY, size).
- `python radar_score.py`: live scorecard. `vol_radar.py` saves each night's top names to `tracker/radar_lists.csv`
  (morning watchlists go there too, with `source=watch`); this grades every list against the next session: each
  name's range percentile vs the liquid S&P 1500, lift, top-10% hit rate, SPY/QQQ for scale. Runs intraday too
  (marked partial, replaced by the after-close run). Results accumulate in `tracker/radar_scores.csv`.
- `python vol_radar.py` after the close (add `--test` to re-check it, `--earnings` for next report dates). Uses HAR + earnings when SEC_USER_AGENT is set; `--no-earnings` to skip. Ranks the
  S&P 1500 by expected next-day move (volatility clustering + attention), tested out-of-sample.
  Also shows expected 5- and 10-day swings (`exp_5d`, `exp_10d`; rank by them with `--horizon 5`)
  and a "moves in progress" table: day 2-3 after a crash, surge or 3x-volume day.
  `python vol_radar.py --test --universe pit500` reruns the test on point-in-time S&P 500 membership
  (survivorship fix; `pit1500` adds today's 400/600 members, which have no free history).
- `python vol_radar.py --log-iv 100`: same list, plus options-implied vol (ATM IV, weekly straddle as
  % of price) for the top 100 names appended to `tracker/iv_log.csv`. Run it nightly; after 4-6 weeks
  we can test whether IV adds to the radar. Commit the CSV now and then so it isn't lost. Since Dec 15 it also
  logs names reporting within 10 sessions that aren't in the top 100 to `tracker/iv_earn_log.csv` (pre-earnings
  implied moves, with report date and timing), kept separate so the straddle test's population doesn't change.
- `python catalyst_test.py` and `python catalyst_test.py --universe pit500`: pre-registered test of four radar
  refinements (earnings timing, each stock's own earnings history, peer reports, a market-regime anchor) plus a
  holiday check. Changes nothing live; rules are in FINDINGS 2026-12-15 and must pass on both universes.
- `python insider_test.py`: pre-registered small-cap cluster insider-buying test (spec in FINDINGS 2026-12-15 night).
  The first run downloads the SEC insider bulk files (~3 GB, cached). In-sample runs (2006-17) are logged as variants;
  `--holdout` runs the 2018+ verdict exactly once (lock file in results/).
- `python vol_radar.py` now shows each forecast as an average plus an 80% band (`range_80%`, `5d_80%`): 8 in 10
  such names land inside it. Until Dec 14 it showed a median-type number (exp of the log forecast), which is about
  10-15% below the average range; the ranking is unchanged. `--test` adds a calibration table per horizon.
- `python vol_decay.py --test`: after a shock day, how fast does daily range fade back to normal? Decay curves by
  event type (crash, surge, earnings, volume-only), half-life, and an out-of-sample check against carrying the
  radar's day-1 forecast forward. `--live` prints the expected path for names shocked in the last 5 sessions.
- `python straddle_paper.py`: **paper only, not a trade signal** (no options until a base strategy is proven).
  Settles a hypothetical ATM straddle on every name in `tracker/iv_log.csv` at its near expiry, after the ask
  and commissions, and asks whether names where the radar expects more than the options price in actually pay.
  Run weekly; meaningless before ~20 nights.
- `python radar_ml.py` (`pip install lightgbm` first): LightGBM challenger to the radar's HAR model,
  same out-of-sample rules, plus Deflated Sharpe and PBO. `--universe pit500` for the survivorship-free run.
- `python zip_rules.py`: reruns ZipTrader's chart claims (death cross, golden cross, 200-day pullback,
  -40% dip buy, +20% week, volume rebound, 3x-volume record breakout...) on the whole S&P 1500 instead
  of the one stock in the video. Notes on his method: `research/ziptrader.md`.
- `python direction.py` / `python direction.py --score`: logs your 9:36 side (long / short / no read) for each plan
  name with the live price, then scores it to the close and 5 days out against a "go with the first minutes"
  baseline. This is the test of whether your read adds edge on top of the radar.
- `python journal.py --paper y`: R-multiple report from `tracker/trades.csv` (paper or real trades).

## Earnings dates and overfitting checks

`bread/earnings.py` pulls every company's earnings-release dates from SEC EDGAR (8-K Item 2.02,
free, ~2004+) and turns them into a "reports between tonight's close and tomorrow's open" flag.
`bread/overfit.py` has the Deflated Sharpe Ratio and PBO: use them before believing any new
backtest, because we've tried many ideas and the best of many tries looks good by luck.

```powershell
$env:SEC_USER_AGENT = "bread-quant your-email@example.com"   # SEC asks for a contact; sent only to sec.gov
python earnings_check.py      # first run downloads ~1,500 companies (~5 min), then cached
```

## Robustness check

`python robustness.py` (3-5 minutes) checks whether the edge is real: worst drawdown
and year-by-year results, results without the biggest winners, 20 random half-universes,
and what happens when you nudge one rule at a time. Pick rules using the in-sample columns.

## Pick tracker

Log every stock call (ZipTrader's, yours, anyone's) in `tracker/picks.csv`:

```
date,ticker,source,direction,thesis,link
2026-12-15,SENS,ZipTrader,long,Eversense 365 rollout,https://youtube.com/...
```

Then run `python score_picks.py --source ZipTrader`. It measures each pick from the next
day's open over 5, 20, 60 and 120 trading days against SPY, plus the worst dip in the first
20 days. Over time this shows whether a source's calls actually beat the market, and over what
holding period.

## Roadmap

1. Run v1 on real data and review the trades together.
2. Daily signal script: the morning list of entries, stop levels and exits to place in Trader+.
3. Catalyst sleeve: earnings dates and post-earnings drift.
4. Options overlay for the brokerage: 60+ day calls in place of shares for top signals.
5. Paper-track 4–6 weeks before the Roth goes live.

## Layout

```
bread/data.py        price download and cache (yfinance)
bread/indicators.py  SMA, ATR, momentum, breakout helpers (no lookahead)
bread/backtest.py    strategy rules, portfolio simulation, metrics
run_backtest.py      CLI: run, compare with SPY, save results
score_picks.py       score the pick tracker
robustness.py        is the edge real or hindsight luck?
run_rotation.py      ETF rotation backtest + current signal
run_setups.py        RSI / MA / volume setup comparison
run_trend_leverage.py trend-filtered 1x/2x/3x Nasdaq
bread/rotation.py    also simulate_weights() for any weight-based strategy
concentration.py     SENS concentration math (Kelly, simulations)
journal.py           trade journal report
orb_test.py          intraday ORB backtest (60 days)
in_play.py           morning stocks-in-play scanner
vol_radar.py         evening expected-movers list + its out-of-sample test
vol_decay.py         how fast post-shock volatility fades (test + live paths)
straddle_paper.py    paper straddle overlay on the radar's names (data only)
radar_ml.py          LightGBM challenger to the radar's HAR model
catalyst_test.py     pre-registered test: earnings timing/history, peer reports, regime anchor, holidays
insider_test.py      pre-registered test: small-cap cluster insider buying (SEC Form 4 bulk data)
bread/insiders.py    SEC insider bulk files + XBRL shares outstanding
bread/iv.py          nightly implied-vol log (tracker/iv_log.csv, iv_earn_log.csv)
bread/sectors.py     GICS sector / sub-industry for today's S&P 1500 (peer groups)
bread/orb.py         ORB rules
bread/universe.py    S&P 1500 universe loader + point-in-time S&P 500 membership
scout_check.py       live levels, stops and sizing for scout ideas
zip_rules.py         ZipTrader's chart rules as an event study on the S&P 1500
research/ziptrader.md  his method as if/then rules, what's testable, where it fits the radar
scout/               weekly scout process, template and watchlists
bread/rotation.py    rotation rules
tests/               mechanics tests on synthetic prices
```
