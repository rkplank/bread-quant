# Findings log

What we've tested and what it showed. Update after every experiment. These are the real-data
runs from the user's machine.

## 2026-12-12

| Test | Result | Verdict |
|---|---|---|
| v1 stock momentum breakout (58 growth names) | 14.9% CAGR vs SPY 14.1%, but -50% max DD; minus top-5 winners: 3.3% CAGR | Edge was hindsight in the ticker list. Dead as-is. |
| v1 parameter neighbors | 10-day time stop hurt in both periods; longer/no time stop better | Let winners run; cut losers with stops, not the clock. |
| ETF momentum rotation (top 2, monthly) | 6.7% CAGR / -28% DD vs SPY 10.3% / -55% | A seatbelt, not an engine. |
| RSI(2) pullback | 61-64% win rate, ~0.00R expectancy | High win rate and no edge. Feels good, makes nothing. |
| RSI(14) <30 pullback | +0.13-0.19R but rarely in the market (~1% CAGR) | Small real edge, too rare to matter alone. |
| RSI(14) cross-up + volume spike | Negative expectancy on ETFs and stocks | Avoid. |
| 9/20 SMA cross + volume | +0.25R on ETFs in both periods, -11% DD; collapses on stocks minus top 5 | Best of the classic setups on ETFs; low exposure. |
| QQQ 2x / 3x + 200-day trend filter (1999-2026) | 2x: 12.1% CAGR but -80% DD (dot-com whipsaws); 3x: -93% DD | The filter alone doesn't make leverage survivable. |

## 2026-12-13

| Test | Result | Verdict |
|---|---|---|
| SENS concentration (2016-2026 history: 22% arith return, 92% vol) | Volatility drag ~42%/yr; Kelly 27% full / 13% half. 5-yr sim median: 90% SENS 0.50x (50% chance of losing half) vs 25% SENS 2.30x vs 100% QQQ 2.46x | 90% SENS is the worst choice even before any opinion on the company |
| Same, assuming SENS averages 40%/yr | Kelly 47% full / 24% half. Median: 90% SENS 1.09x (34% chance of losing half), 25% SENS 2.87x (best), 100% QQQ 2.46x | Even if the thesis is right, ~20-25% beats 90% |
| Episodic pivot, daily bars, S&P 1500 (2012-2026) | 1,100-1,240 trades, exp_R +0.01 to +0.06, CAGR negative in both periods; worse without top 5 | Daily-bar version fails. Caveat: real EP traders enter on gap day intraday and judge catalyst quality, which daily data can't do |
| Stocks-in-play ORB, 5-min bars, S&P 1500, Sep 18 - Dec 11 2026 (60 days) | Paper rules: 987 trades, 7.7% win rate, -0.51R gross / -0.78R net. Long-only, 5-min-bar stop: -0.13R gross. Best: bar stop + RVOL >= 3, 209 trades, -0.04R gross, ~0% total | No edge in this window. The 10%-ATR-stop rows are biased low: on 5-min bars we can't tell whether the stop or the entry came first, so we count the stop (the paper used 1-min bars). The bar-stop rows are fairer and still flat to negative |
| ZipTrader method review (6 videos, Nov 29 - Dec 13) | Long-term growth investor: no stops, targets or sell rules on any of 17 picks; every stat is a 1-year return on the stock he's pitching (n = 1 to 19). His own cyber baselines: golden cross 84% vs 75% any day, stretch 71% vs 67%, 50-day dip 71% vs 72% | His chart stats are anecdotes, not evidence. Rules written up in `research/ziptrader.md`; chart rules queued in `zip_rules.py` (run pending). Pelosi copy trading = dead (signal ends Jan 3, 2027). The one idea worth a real test is "sales +40% while price is -30%+ off the record", which needs SEC revenue data |
| ZipTrader chart rules, S&P 1500 event study (`zip_rules.py`, 2012-2026, split 2020, 20-day cooldown) | 10-20 day edge vs a random day is about 0 for every rule (-0.6 to +0.7%). Death cross and golden cross are about 0 at every horizon. 1-year edges look big for the rules that fire on volatile stocks: +20% week +9 / +23%, 50% stretch +11 / +12%, volume rebound +3 / +14%, -40% dip +1 / +9%, gap-down reversal +3 / +9% (pre-2020 / 2020+). Pain: worst dip in 20 days averages -10 to -13%. Nasdaq -15%: 8 events, mixed | Useless for ~10-day swings, so it doesn't add a timing edge for the radar. The 1-year "wins" are probably survivorship: the universe is today's members, so volatile stocks that later died are missing. |
| Same, volatility-matched baseline (`edge_vm_252`, pre-2020 / 2020+) | Death cross 0 / +1.7, golden cross -0.6 / -0.9, under 200-day after a run +0.7 / +2.0, -40% dip -0.9 / +5.5, +20% week +3.6 / +11.4, 50% stretch +6.2 / +1.4, volume rebound -0.2 / +4.4, 3x-volume record +1.3 / +0.8, gap-down reversal +2.2 / +5.0. 10-day vol-matched edge -0.9 to +0.5 for all | Survivorship explained about half to most of the 1-year edge. Dead for swings: death/golden cross, -40% dip (negative pre-2020), volume rebound, record breakout. Only +20% week holds up clearly in both periods, and that's plain 12-month momentum, a known factor (and it still has some survivorship left). Parked as a possible Roth idea, to confirm on point-in-time S&P 500 membership before anything else |
| ZipTrader Nov-video rules (`zip_rules.py`, same setup; 10-day vol-matched edge pre-2020 / 2020+, then 1-year) | "Breathing or breaking" swing reclaim: +0.4 / -0.3 (10d), -4.6 / -0.4 (1y); with rising 200-day +0.5 / -0.1, -3.0 / -0.4. Capitulation bar (he says don't buy): +0.6 / -0.3, -0.5 / +3.9. 5 straight down weeks: +0.4 / +0.2, -0.5 / +2.7. 23% under 200-day: +0.5 / -0.2, -2.3 / +6.5. RSI <= 15: +1.1 / -3.1, -3.8 / +26.2 (crash clusters, -23% avg 20-day dip). VIX >= 35 then buy QQQ: 9 events, +5.9 / +2.5 (10d), +4.5 / +13.5 (1y) vs QQQ's normal return | His key swing trigger (close above the last bounce high) has no edge: dead. "Don't buy the capitulation bar" isn't supported either; buying it is about the same as a random day. 5 down weeks is consistently positive but only ~0.3%/10 days, about what costs eat. VIX >= 35 is the only one that held up, but 9 events is too few to trust; at most a "buy more QQQ in tranches" rule for the Roth |
| Earnings flag for the volatility radar (SEC EDGAR 8-K Item 2.02, S&P 1500, 2012-2026; run had a time-zone bug that pushed pre-open reports one day late) | Next-day range on reporting nights 1.49x / 1.59x ATR vs 0.89x / 0.90x other nights (pre-2020 / 2020+). Top-25 lift OOS: ATR% 2.24x, ATR% x 1.67 earnings multiplier 2.33x; HAR 2.35x, HAR + earnings 2.41x (74% of picks in the day's top-10% movers) | Earnings add a real but modest lift on top of HAR, even with half the events mis-dated. Fix pushed (UTC -> Eastern); rerun expected to show a bigger effect |
| Earnings flag for the volatility radar, corrected (EDGAR UTC timestamps converted to Eastern; S&P 1500, HAR fitted 2012-19) | Earnings weight +0.89 in log terms: reporting nights' next-day range ~2.4x normal. Top-25 lift: HAR 2.23x / 2.35x, HAR + earnings 2.50x / 2.62x (pre-2020 / 2020+); 78% of OOS picks in the day's top-10% movers vs 74% HAR, 68% ATR% | Best radar so far, and it holds out of sample. Earnings is the single most useful feature we've added. Use HAR + earnings for the live list. Still says nothing about direction |
| ZipTrader pick tracker, first read (31 picks Oct 22 - Dec 13; first call per ticker; entry next open; user's run Dec 13) | 20-day: n = 14, beat SPY 29%, avg -15.7% vs SPY, median -18.3% (MAIN n = 5: -10.0%; SIDE n = 9: -18.8%). Worst 20-day dips -25% to -54% on the Oct 22 - Nov 11 calls. Picks made at/after the Nov 20 low bounced (BE +33%, SNDK +28% in 5 days) | Too early and too correlated for a verdict: nearly all picks are one bet on AI infrastructure, so this mostly measures the Nov AI selloff. It shows the risk: with our stops at 3-5% risk, almost every Oct-Nov call would have been stopped out. Re-score at ~50 picks |

## Big picture so far

No purely technical rule we tested (including daily-bar episodic pivots and the 60-day intraday ORB) beats buying and holding the index
on a risk-adjusted basis once hindsight is removed. That matches the research on simple
technical rules: they're widely known and mostly arbitraged away. Edge for a small account
more likely comes from (1) information work (the scout, measured in the tracker), (2) sizing and
stops that prevent ruin, and (3) taxes and account location.

**Current signals (Dec 11 close):** QQQ is 6.5% below its 200-day SMA (risk off). Rotation holds XLV + XLP (defensive).
