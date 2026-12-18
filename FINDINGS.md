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
| Survivorship fix: radar test on point-in-time S&P 500 membership (`vol_radar.py --test --universe pit500`, fja05680/sp500 lists; no earnings feature this run) | Coverage: 95% of member-days 2012-19, 98% 2020+ have Yahoo prices (~200 past members with no data, mostly acquired/bankrupt). OOS 2020+ top-25 lift, next day: HAR 1.89x vs ATR% 1.85x (57% vs 55% of picks in the day's top-10% movers). Same run on today's S&P 1500: HAR 2.35x vs ATR% 2.24x (74% vs 68%) | HAR still beats ATR% without survivorship, but by less (+0.04x vs +0.11x). The lift numbers aren't comparable across universes (500 large caps vs 1500 incl. small caps); compare models within one. S&P 400/600 have no free history, so the S&P 1500 figures stay somewhat optimistic |
| Radar 5- and 10-day range (high-low over the next 5 / 10 sessions; one HAR per horizon, fit 2012-19; no earnings this run) | OOS lift, today's S&P 1500: 5-day HAR 2.31x vs ATR% 2.23x (72% vs 68% in top 10%); 10-day 2.29x vs 2.22x (72% vs 67%). PIT S&P 500: 5-day 1.88x vs 1.84x; 10-day 1.86x vs 1.83x. Weights barely change by horizon (22-day range dominates), so the 1-, 5- and 10-day lists are nearly the same names | Multi-day swing forecasts hold out of sample with the same small edge over ATR%. Use exp_5d / exp_10d to size how far a swing can run, not to pick different names |
| "Move in progress" flags (shock = close-to-close >= 2.5 ATR or volume >= 3x; day 1, and day 2-3) | Weights negative at every horizon: shocked names' range is 0.84-0.92x what the HAR inputs imply. OOS realized/expected 1.09-1.14 vs 1.15-1.17 for all stocks. They still move more than average in absolute terms (5-day 8.9-9.9% vs 8.0%), and adding the flags leaves lift unchanged (2.31x -> 2.31x) | No predictive value beyond HAR: after a shock, volatility fades faster than the recent range suggests. Keep the flag as a label and the "in progress" table as context only. Don't rank by it |
| LightGBM challenger vs HAR + earnings (`radar_ml.py --universe pit500`; 4 settings chosen on 2018-19, fit 2012-19, judged 2020+; extra features: price, dollar volume, market vol, range expansion, signed move, shock flags) | OOS top-25 lift, 1 / 5 / 10-day: LightGBM (chosen) 2.04x / 1.94x / 1.87x vs HAR + earnings 2.08x / 1.95x / 1.90x vs ATR% 1.85x / 1.84x / 1.83x. Chosen LightGBM's top-25 range -0.9% / -0.0% / -0.8% vs HAR's, better on 45-52% of days; Deflated Sharpe 0.00 / 0.18 / 0.01; PBO 0.03 / 0.42 / 0.32. Importance: r5, r22, atr_pct, earn | Dead. A tree model on the same data ties or loses to the HAR regression at every horizon. HAR + earnings stays the radar's model. Better forecasts will need new information (implied vol, more catalysts), not a fancier model |
| Earnings feature on point-in-time S&P 500 (same run) | OOS 1-day lift: HAR + earnings 2.08x vs HAR alone 1.89x vs ATR% 1.85x (64% vs 57% vs 55% of picks in the day's top-10% movers) | Earnings is most of the radar's real edge once survivorship is removed: about +0.2x lift over ATR%, vs +0.04x for HAR alone. Always run the radar with SEC_USER_AGENT set |
| Implied-vol log started (`vol_radar.py --log-iv 100`, Dec 11 close, run Dec 13) | 98 of 100 names had option data, 96 with live bid/ask | Forward test only; score once there are 4-6 weeks of nightly rows |
| ZipTrader pick tracker vs SPY / QQQ / SMH (52 picks, Aug 10 - Dec 13 videos, first call per ticker, entry next open; user's run Dec 14) | 60-day (n = 20): beat SPY 30%, avg -9.7%, median -17.9%; vs QQQ avg -6.4%, median -14.6%; vs SMH avg +4.3%, median -4.7% (SMH itself fell, so that bar was low). 20-day (n = 39): beat SPY 33%, median -7.7%. MAIN picks did worse than SIDE: 20-day beat SPY 24% (avg -9.7%) vs 41% (avg -0.8%). Averages are carried by a few winners (ZS +88%, PANW +58%, TEM +48%, CRWD +39% vs SMH at 60d); 40-50% losses were common (APLD, CLSK, CRWV, RDW, IREN, NBIS) | No sign of stock-picking skill so far: the typical pick lost to every benchmark at every horizon, and his highest-conviction calls did worst. The payoff is lottery-like (a few big winners, many big losers), which our 3-5% risk stops and 20-35% sizing handle badly. Use him as a theme/idea feed only; never size off his conviction. Caveat: one regime (includes the Nov AI selloff), small n. June-July picks will add 120-day results |

## 2026-12-14

| Test | Result | Verdict |
|---|---|---|
| Live radar day 1: Dec 14 watchlist (radar names RH, BHF, VSAT, MU, CIEN, LEU + IESC scout swing idea), `radar_score.py --date 2026-12-11 --source watch`, final after the close (user's run; a 12:53 ET partial looked about the same) | Range percentile vs 1,300 liquid S&P 1500 names: RH 99, BHF 99, CIEN 99, VSAT 98, MU 98, LEU 89, IESC 53. Universe mean range 3.7% (median 3.3%); SPY 2.0%, QQQ 2.9%. All 7: lift 2.29x (2.10x counting each group once), 71% in the top 10%. Radar names only: 5/6 in the top 10% (LEU just missed at 89), lift ~2.5x. Predicted vs actual range: RH 10.5/10.8%, BHF 8.9/10.6%, CIEN 7.4/10.3%, MU 7.3/9.0%, VSAT 7.8/8.7%, LEU 7.5/5.9%. Direction: RH -9.9%, BHF +9.9%, CIEN +2.9%, VSAT -2.7%, MU -2.3%, LEU +0.8% | A good first day, in line with the backtest (about 2.1-2.6x, 64-78%). Forecasts were well calibrated (5 of 6 at or above their predicted range). Still one session, and RH/BHF were the easiest calls (day 2 after a crash), so this confirms nothing yet. Direction was split 3 up / 3 down: the radar says where, not which way. Judge after 10-20 sessions |
| Process change (not a test): watch view + direction log (Dec 14 evening) | The radar ranking is unchanged. Display: correlated names grouped (market-adjusted 60-day return correlation >= 0.4 with every group member; the first version used raw correlation >= 0.5 on the group average and put 15 of 25 names, incl. LBRT and DOCN, in one group), earnings-tonight names set apart. New `direction.py` logs the user's 9:36 side per name, scored vs a first-minutes baseline. The 0.4 cutoff is a judgment call, not tuned | Starts the data the plan depends on: does the user's read of direction add edge? Zero observations so far. Judge after 30+ calls |

## 2026-12-15: model changes (structure, not fitted to day 1)

Rule for telling refinement from curve-fitting: each change below is justified by how this kind of edge works or by
earlier backtests, not by Dec 14's outcome. Each has its pass/fail criteria written down **before** the real-data run.

| Change | Reasoning | Result | Verdict |
|---|---|---|---|
| **1. Calibration: forecast is now a distribution** (`vol_radar.py`: mean + 80% band per horizon; `radar_score.py` tracks realized/mean and band coverage live, plus realized 5- and 10-day ranges) | The old number was exp(average log range), which is a median-type figure. The mean of a log-model forecast is higher by the spread of its errors. The Dec 13 backtest already showed this: OOS realized/expected was 1.15-1.17 for all stocks. Day 1's "5 of 6 at or above forecast" (mean actual 9.2% vs mean forecast 8.2%, ratio 1.12) is that same known gap, not evidence of a model miss, and was not used to fit anything. The band comes from a second regression for each name's uncertainty and the fit period's actual error distribution (no normal assumption). On simulated data: realized/mean 0.99, 80% band covers 80%, top picks realized/mean ~0.94 (selection: the names ranked highest are partly there because their forecast ran high) | **Pending: user's run of `vol_radar.py --test` (current and pit500).** Pass if OOS all-stocks realized/mean is within 0.95-1.05 and band coverage within 75-85% on both universes. The ranking switches to mean or p90 only if that lifts OOS lift by at least 0.05x on BOTH universes; otherwise ranking stays as is | Display change is live; the ranking is unchanged. Expect the shown numbers to be ~10-15% higher than before Dec 15 for the same names |
| **2. Volatility decay** (new `vol_decay.py`) | He holds 2-10 days, so the shape of the fade matters more than the day-1 number. Dec 13 found shocked names' range runs 0.84-0.92x what HAR implies (vol fades faster than the inputs suggest). Now measured directly: shock events (same rule as the radar, 10-session cooldown), daily range / pre-shock 60-day normal for days 1-15, per-day regression on day-0 inputs, half-life of the excess, scored OOS against carrying the radar's day-1 mean forecast forward. On simulated data with a known 1.9-day half-life it recovers 1.9 | **Pending: user's run of `vol_decay.py --test` (current and pit500, SEC_USER_AGENT set).** Use the decay path for day-3+ stop sizing only if its "sum 1-10" error beats flat HAR out of sample on both universes. Prediction written before the run: flat HAR's bias falls below 1 by day 3-5 (it overstates later days) | Not used for anything until the run. `--live` is for context only |
| **3. Direction formally dropped as a model goal** | Volatility clusters and is forecastable; returns mostly aren't. Every direction-flavoured rule here failed OOS (v1 breakout, RSI, MA cross, episodic pivot, ORB, ZipTrader chart rules), and the radar's day 1 split 3 up / 3 down as expected. No more model effort on direction. `direction.py` stays: it tests the USER's read, which is the actual thesis | Decision, not a test | The radar's output text and README now say so. Re-open only with new information (e.g. order flow), never with more price features |
| **4. Straddle overlay, paper only** (new `straddle_paper.py`; `bread/iv.py` now also logs straddle bid/ask) | He's open to options eventually, but the guardrail (no options until a base strategy is proven) stands, so this is data collection. The honest question is NOT whether radar names move big (options already price that) but whether the radar expects MORE than the straddle price: the key split is radar-forecast / straddle price, top vs bottom half each night. Held to the near expiry, entered at the ask, $0.65/contract, ITM leg sold at 98% of intrinsic | **Pending: needs ~20 nights / ~300 settled straddles of `--log-iv 100` data.** Kill criteria: if, after that, the "radar > IV" half's ask-fill return isn't positive with t >= 2 across nights AND better than the "radar <= IV" half, the radar knows nothing the options market doesn't and the overlay is dead | Nothing to trade. Earnings-window straddles are reported separately (IV crush usually makes them losers) |

### 2026-12-15 results (user's runs, same night)

| Test | Result | Verdict |
|---|---|---|
| Calibration, `vol_radar.py --test --universe pit500` (1 / 5 / 10-day) | IS 2012-19: realized/mean 1.00 / 1.00 / 1.00, band coverage 80% at every horizon. OOS 2020+: all stocks realized/mean 1.04 / 1.06 / 1.06, coverage 81% / 81% / 81% (above p90: 11-12%). Top 25: 1.04 / 1.07 / 1.10, coverage 81% / 79% / 79%, above p90 12% / 14% / 15%. Top forecast decile under-forecast most (1-day 5.7% -> 6.3%). Old point: realized/old point 1.14-1.19, as expected. Ranking by mean or p90 = identical lift (2.08x / 1.95x / 1.90x) | **Band: pass** (75-85% on every horizon). **Mean: pass at 1 day, narrow fail at 5 and 10 days** (1.06 vs the 1.05 bar). The miss runs the wrong way for a winner's curse: OOS under-forecasts, worst for top picks over 10 days, which would be more vol in 2020+ than in the 2012-19 fit (average range 2.9% vs 2.1%). Not corrected with an OOS fudge factor, which would spend the test. The live model refits on all history through last night, so it already includes 2020+. Practical read: for top names over 5-10 days, the band's top end gets hit about 1 time in 7, not 1 in 10. **Ranking stays as is** (no variant won). Same run on today's S&P 1500: all stocks realized/mean 1.04 / 1.05 / 1.06, coverage 81% at every horizon; top 25: 1.01 / 1.06 / 1.10, above p90 11% / 13% / 15%; ranking variants tie (2.63x / 2.42x / 2.36x). Final: band passes on both universes; mean passes at 1 day, borderline at 5, fails narrowly at 10 (both universes) |
| Vol decay, `vol_decay.py --test` (S&P 1500 today: 18k / 26k events; PIT 500: 9k / 10k) | Median range vs pre-shock normal, 2020+: day 0 about 2.8-3.0x, **day 1 1.25x, day 2 1.07x, day 3 1.00x**. By kind: earnings 1.46 -> 1.17 -> 1.05 -> 1.00 (below normal from day 5 on); surge 1.16 -> 1.02 -> 0.98; volume-only below normal from day 1 (0.99, 0.90); **crash is the exception: 1.54 / 1.34 / 1.26 / 1.19 / 1.19 / 1.16 through day 6, normal only by day 8**. Day-0 shock size adds nothing on its own (x1 weight about 0); the 5- and 22-day ranges carry the information. OOS error, sum of days 1-10 (current / PIT 500): decay model 0.22 / 0.23, flat HAR 0.31 / 0.32, flat r22 0.22 / 0.23, baseline 0.26 / 0.27. Bias: decay 1.03 / 1.04, flat HAR 0.84 / 0.85, flat r22 1.09 / 1.11. Flat HAR bias by day: 1.07, 0.91, 0.86, 0.84, 0.82, ... 0.78-0.80 by days 7-10 | **Prediction confirmed: carrying the day-1 forecast forward overstates days 2-10, by 15-22% from day 4 on.** By the pre-set rule the decay model **passes** (beats flat HAR on both universes). Blunt caveat: it only ties the plain 22-day average range on accuracy; what it adds is less bias (1.03 vs 1.10) and the by-kind shape. Rule of thumb for a 2-10 day hold: after an earnings gap, surge or volume spike, expect normal range from day 3 on; after a crash, about 1.2-1.3x for a week. The "half-life" figure (1.4-5.8 sessions) is unreliable: the model's mean path levels off above 1.0 (skew), so read the median curves instead |

## 2026-12-15 (evening): catalyst test, pre-registered (rules written before any real-data run)

Why: LightGBM on the same price data lost to HAR (Dec 13), and on point-in-time S&P 500 most of the radar's edge
is earnings. So the next gains need new INFORMATION, mostly better earnings information. One script,
`catalyst_test.py`, tests four ideas on the usual split (fit 2012-19, judge 2020+) on both universes (today's
S&P 1500 and PIT S&P 500). The rules below were checked on simulated data before any real run: it recovers planted
effects, and none of H1-H3 passes on a null simulation (tests/test_catalyst.py). **A rule counts only if it passes on
BOTH universes.** Nothing live changes until then; a pass gets wired into `vol_radar.py` as its own logged change.

| Idea | Why (evidence) | Pass rule (pre-registered) |
|---|---|---|
| **H1 earnings timing**: split the flag by 8-K acceptance time: before the open, after the close, or during market hours. Mid-session filings also get a "maybe it already reacted" flag on the evening before the filing day | A mid-session 8-K often follows a pre-open press release, so the history may date those reports a day late (the script prints how often the filing day outmoves the next day). Pre-open reports carry ~28% more volatility on days 2-5, and options under-price it (Lyle, Rigsby, Stephan & Yohn 2018) | OOS top-25 lift on earnings-heavy days up >= 0.05x at 1 day, or >= 0.03x at both 5 and 10 days; all-days lift not lower by more than 0.01x at any horizon |
| **H2 own earnings history**: each stock's typical earnings reaction (average log of reaction-day range / normal 22-day range over up to its last 8 reports, shrunk toward the typical stock with weight n/(n+2)) | The flat flag treats a utility and a software stock alike (+0.89 log for everyone). Options price each stock's own earnings move; pre-earnings implied vol predicts move size reasonably well (Arjun, Lipkin & Tatevossian 2025, J. Risk) | Earnings-night rank correlation (forecast vs realized among that night's reporters) up >= 0.05 at 1 day; history weight > 0; all-days lift not lower by more than 0.01x at any horizon |
| **H3 peer reports**: a same-GICS-sub-industry peer reports tonight (plus a bellwether version: the reporting peer trades at least as much) | Peers' implied vol moves with the first announcer's around its report (Hann, Kim & Zheng 2019, Review of Accounting Studies). Example: MU reports Dec 17 | Peer weight > 0 (2012-19 fit); without the term, OOS realized/forecast for peer-report names >= 1.05x that of all stocks; with it, within +/-0.03 of all stocks; all-days lift not lower by more than 0.01x |
| **H4 market-regime anchor**: log median 22-day range across names as an extra input (same number for every stock on a day, so it moves the level, not the ranking) | The 5/10-day mean ran 5-6% low in 2020+, a regime shift from the 2012-19 fit. Panel models that share information across assets forecast better (Bollerslev, Hood, Huss & Pedersen 2018, RFS) | OOS realized/mean (all stocks) within 0.95-1.05 at 1, 5 and 10 days, and 80% band coverage within 75-85%, on both universes |
| Holiday check (descriptive) | Five holiday-affected sessions in the next three weeks | If OOS realized/mean on half days or sessions next to a holiday is below 0.90 on both universes, the live list gets a display note. No model change |

Process change, same date: the nightly `--log-iv` run also logs names reporting within 10 sessions that aren't in
the top N, to `tracker/iv_earn_log.csv`, with their report date and timing. It's a separate file, so the straddle
test's population in `iv_log.csv` is unchanged. Purpose: later, test the earnings-size model against the options
market's own implied earnings move.

## 2026-12-15 (results): catalyst test, user's run on both universes. Verdict: H2 adopted, H1/H3/H4 rejected

OOS 2020+, top 25. "current" = today's S&P 1500, "pit500" = point-in-time S&P 500.

| | current | pit500 | Verdict |
|---|---|---|---|
| H1 timing split, 1-day heavy-day lift | 3.04x -> 3.07x | 2.34x -> 2.36x | **fail** (needed +0.05) |
| H2 own history, earnings-night rank corr. (1 day) | 0.51 -> 0.59 (M0 0.46) | 0.45 -> 0.55 (M0 0.38) | **PASS both** (weight +0.81/+0.77; no harm) |
| H2, all-days lift 1 / 5 / 10 days | 2.63 -> 2.67 / 2.42 -> 2.44 / 2.35 -> 2.36 | 2.08 -> 2.10 / 1.95 -> 1.96 / 1.90 -> 1.91 | small gain |
| H3 peers, peer-name realized/forecast without the term | 1.02 / 1.01 / 1.01 | 1.03 / 1.00 / 1.00 | **fail** (needed >= 1.05: peers already priced in) |
| H4 regime, OOS realized/mean 1 / 5 / 10 days | 1.06 / 1.09 / 1.12 (vs 1.04 / 1.06 / 1.06 without) | 1.05 / 1.08 / 1.11 | **fail** (made calibration WORSE) |
| Half days, realized/forecast | 0.77 | 0.78 | below 0.90 on both: display note (pre-registered) |
| Dec 26-31, realized/forecast | 0.88 | 0.85 | descriptive; note shown too |
| Next to a holiday | 1.00 | 1.00 | nothing |

Timing diagnostic (descriptive): mid-session 8-Ks are 10% (2012-19) and 3-4% (2020+) of reports. Their FILING day
moved 1.96-2.17x normal vs 1.15-1.17x the next day, and the filing day was bigger 79-84% of the time. So the old
live flag dated most of them a day late (the press release went out pre-open). Fitted weight on the "maybe already
reacted" flag: x2.34 / x2.25 at 1 day. Few events, so it barely moves the overall lift, but it's a labeling fix.

**What changed live (same date, branch claude/radar-own-history):** `vol_radar.py` now fits the H2 model ("M2": timing
split + own earnings history + shock flags) whenever earnings are on. H1 failed as a ranking gain on its own but is
kept because M2 was tested with it inside, and it fixes the mid-session dating. Tonight's reporters (from Yahoo) get
the before-open or after-close flag by Yahoo's time (unknown -> after-close; weights x2.67 vs x2.54, nearly equal)
plus their own-history term from all past EDGAR reports. EDGAR flags already known for tonight are kept even if
Yahoo's date has rolled forward. H3 and H4 are not used. Half-day and Dec 26-31 notes print under the list.

What to expect, honestly: the overall list barely changes (+0.02-0.04x lift). The gain is on earnings nights:
the model now tells a stock that always moves 5x on earnings from one that moves 1.5x. Calibration is unchanged
(mean still 4-6% low in 2020+, top names 10-12% low at 10 days).

## 2026-12-15: who actually makes money (research pass from the sizing thread, logged here)

| Finding | Source |
|---|---|
| Retail purchases concentrate in **attention-grabbing stocks** (heavy volume, extreme moves, news), which then underperform. A long-short on extreme retail order imbalance earns about -14.8%/yr among heavily retail-traded stocks vs +6.6% among the rest; smaller trades lean harder into attention stocks and do worse | Barber, Lin & Odean (2024), "Resolving a Paradox: Retail Trades Positively Predict Returns but Are Not Profitable", JFQA 59(6) |
| Taiwan: the top 500 day traders by prior-year return earn 37.9 bps/day after fees, but **fewer than 1%** of day traders predictably beat the market after fees | Barber, Lee, Liu & Odean (2014), "The Cross-Section of Speculator Skill: Evidence from Day Trading", J. Financial Markets 18 |
| Brazil: about 97% of individuals who kept day trading mini-index futures for 300+ days lost money | Chague, De-Losso & Giovannetti (2019), "Day Trading for a Living?" |
| Trend following has the best long-run record of the systematic styles: positive across 110+ years and many markets | Hurst, Ooi & Pedersen (AQR), "A Century of Evidence on Trend-Following Investing" |

**What it means for the radar (blunt):** the radar's top 25 is the attention set by construction (big expected moves,
heavy volume, earnings). That's where retail buyers lose on average. Getting better at finding the moves
(H1-H3) doesn't make those moves easier to trade. Unless something else supplies the edge, it just points more
precisely at the trap. So:
1. The list is a watch list, never a buy list. The only candidate direction edge is the user's own read, which
   `direction.py` measures: 0 calls logged so far, judge after 30+. No real money on radar names before that.
2. The documented losing behavior is buying after an extreme up-move on heavy volume and news, i.e. chasing. The
   defenses already in place are the plan-file rule (no written invalidation = no trade) and 1% risk. A 9:36 entry
   far above the opening range should be logged as a chase.
3. The one edge the radar could have without calling direction is pricing: does it forecast moves better than options
   imply? That's the straddle test (~20 nights) plus, for earnings, `iv_earn_log.csv`.
4. If neither the direction log nor the straddle test shows an edge, the honest conclusion is that the radar is a risk
   tool (stop sizing, avoiding surprise volatility), not a profit engine. Then the evidence points to trend following
   and the index for the money, with the radar kept for risk.

## 2026-12-15: SENS year-end guidance claim

2026-12-15 SENS year-end guidance claim. Claim: Goodnow releases guidance unannounced at year end. Record: Senseonics' preliminary Q4 revenue and guidance releases came Jan 5 2017, Jan 2 2024, Jan 8 2025, Jan 12 2026, all early January ahead of JPM healthcare week and none in December. The 2027 guide was pre-announced on the Q3 call (CFO: 'beginning of 2027', 'certainly a $100M company'). Price reactions were mixed: +42% after hours Jan 2025 (Eversense 365 launch news), -5% Jan 2026. Verdict: FAILED as a reason to hold to Dec 31. Nothing in the record lands in December, and the headline number is already public.

## 2026-12-15 (evening): bug fix, forecast mean

The live run showed 5-day expected ranges of 2,000-30,000%. Cause: a few extreme standardized errors (bad price rows,
or rows where the error model hit its floor) inside the mean's correction factor. Fix: trim the top and bottom 0.1% of
standardized errors before averaging. Quantiles, the 80% band and the ranking are unaffected; normal-case means move <0.1%.

## 2026-12-15 (evening): pivot. The radar becomes a risk-and-pricing engine, not a nightly watchlist

Why: the user said plainly that he doesn't believe he has a direction edge and that his past returns were luck. The
evidence agrees. The radar's selling point as a watchlist is thin: it puts 78% of its top names in the day's top 10%
of movers vs 68% for a plain recent-range (ATR%) sort, about 10 points, and most of that gap is the earnings calendar.
And it selects exactly the attention stocks where retail traders lose on average (entry above). A better list of
big movers doesn't help someone without a direction edge trade them.

What the radar is for now:
1. **Pricing:** compare its calibrated range forecasts with the options market's implied move. Buy the move where the
   radar is reliably above implied, sell it where it's reliably below. Paper only until it passes a pre-registered
   test over 60-100 events (data: the nightly `--log-iv 100` run, iv_log.csv and iv_earn_log.csv).
2. **Risk:** a view of his own holdings across both accounts: volatility-based sizing, concentration, loss harvesting,
   long-term-gain timing and wash sales.

Dropped as products: the nightly watchlist, the 4:15 / 9:36 / OTOCO hand-trading routine and the day-one strategy
doc. Nothing is removed from the repo yet. The nightly radar run continues because the pricing test grows on it.

He explicitly rejected "buy the index and stop building" as an end state. Building continues, but every line of work
gets a written kill-or-pivot rule before it starts, in the same pre-registered style as the tests above.

## 2026-12-15 (night): insider cluster test, pre-registered (spec logged before any data is pulled)

Why: the pivot (above) needs an edge that doesn't depend on the user's direction read. Open-market buying by
several insiders at once in small companies is one of the better-documented candidates. `insider_test.py` tests it.
Spec from the pricing thread (user approved the direction). My implementation choices are marked (impl).

- **Data:** SEC Insider Transactions Data Sets (Forms 3/4/5, quarterly bulk files, 2006 Q1 on). Code P open-market
  purchases (acquired), non-derivative only; amendments dropped. (impl) Any filing where a reporting owner is a 10% owner
  is excluded entirely (funds often co-file with a director).
- **Signal:** 2+ distinct officers or directors buying within 30 calendar days, combined >= $100k. (impl) Checked on each
  filing date using only filings known by then: the 30-day window ends at the latest trade in that day's filings.
  One event per company per 90 calendar days.
- **Universe at the signal date:** US common stock, point-in-time market cap $50M-$2B, close > $2, 20-day average
  dollar volume > $250k. (impl) Shares outstanding = latest SEC XBRL cover-page figure filed on or before the signal
  date; if none (most pre-2011 small caps), the earliest figure filed within 3 years after. Otherwise dropped, counted.
- **Entry:** next session's open after the Form 4 filing date (not the trade date). **Exit:** close of the 63rd session
  (entry day counted). 21 and 126 are reported; the verdict uses 63.
- **Costs:** 0.5% each way under $300M market cap, 0.25% otherwise.
- **Benchmarks:** abnormal return = stock return minus IWM over the same open-to-close window. QQQ for the money bar.
- **Survivorship:** if a name's prices stop mid-hold, book -30%, and report how many. (impl) Signals with no Yahoo
  price at all (mostly delisted since) can't be tested and are counted. As a descriptive worst case, the report also
  shows the result if every one of them had returned -30%.
- **Split:** tune on signals filed 2006-2017. Holdout 2018-2026 is run exactly once (`--holdout` writes a lock file
  and refuses a second run). Every in-sample variant is logged to `results/insider_variants.csv`; the count is reported.
- **Pass (holdout, all required):** mean 63-day abnormal return vs IWM > 2% after costs; t > 2 ((impl) on calendar-month
  averages, because overlapping holds make per-event t too optimistic); positive in >= 60% of signal years (years with
  10+ events); and an equal-weight portfolio with at most 10 positions (each new event gets 1/10 of current equity if
  a slot is free, else skipped) beats QQQ buy-and-hold after costs over the holdout.
- **Spec clarification (same night, before any data was pulled; pricing-thread review):** untestable signals (no
  ticker or no Yahoo prices, mostly delisted since) count IN the pass statistics at -30% minus 0.5% costs each way,
  against IWM over the window they would have had. They also sit in the portfolio as -30% positions. Leaving them out
  flatters exactly the micro caps this test is about. The report shows both versions; the verdict uses the one that
  includes them. (They skip the price/size screen, which can only make the test stricter.)
- **Known limitation:** the pre-XBRL share count uses the earliest figure filed within 3 years AFTER the signal. That's
  mild lookahead, and firms that died before filing XBRL silently drop out of the cap screen, so the 2006-2010 part of
  the tuning window carries some survivorship bias. The 2018+ holdout isn't affected (XBRL covers it).
- **Kill rule:** fail -> this line of work stops. No re-tuning on the holdout.
- Separate later tests, not this one: LLM reading of surrounding filings, regime conditioning, congressional-leader
  overlay (45-day disclosure lag).

## 2026-12-15 (late night): insider test reporting additions, made before any results were seen

Added while the first in-sample run was still downloading; nobody had seen a number. **The pre-registered verdict rule
is unchanged** (untestable signals still count at -30%; same four pass conditions). These are disclosure and plumbing:

- **Untestable share:** the report prints, per period and per signal year, how many completed 63-day events are
  untestable (no ticker or no Yahoo prices) and booked at the flat -30%.
- **Breakeven line:** the average raw 63-day return (before 0.5% costs each way) the untestable signals would need for
  the 63-day pass test (mean abnormal > 2% AND monthly t > 2) to clear, with testable names as measured; also the
  breakeven for each half alone. Why: many 2006-2017 small caps vanished through takeovers at a premium, not
  bankruptcy, so the -30% assumption could decide the verdict by itself. Breakeven below -30% = passes regardless;
  far above a realistic takeover/bankruptcy mix = fails regardless; in between = the assumption decides, say so.
- **Transient Yahoo failures:** yfinance answered "possibly delisted" for live tickers (AAON, ABR, ACM). Empty answers
  are now retried twice in small batches before a name counts as untestable (all price loads, not just this test).
- **`--report-only`:** reprints the in-sample report from the cache (prices of any age, names Yahoo refused earlier
  asked again). A run with the same settings as an earlier one is never logged as a new variant (any mode); the
  variant count is the number of distinct settings.

## 2026-12-15 (6:37 PM ET run): insider test in-sample result, variant 1 — INCONCLUSIVE

User's first in-sample run, spec settings (variant 1). **Holdout untouched.**

- **Testable (still-listed) signals 2006-17:** 1,701 events. 63-day abnormal vs IWM **+4.20%** (median +1.09%),
  t 4.53 over 128 months, 11 of 11 years positive, beat IWM 53%. This is a **survivorship-biased upper bound**:
  every one of these companies survived to 2026.
- **Untestable:** 7,478 of 9,179 in-sample signals (81%); 9,719 of 20,390 overall (no ticker 9,319, no prices 400).
  At the flat -30% the verdict statistic prints -25.8% and the portfolio -100%. That is an **artifact of the booking
  rule**, not a result: "no current ticker" mostly means the company vanished years after the signal, not during the
  63-day hold. Breakeven: the untestable names would need about +1.5% mean abnormal for the mean to clear 2%.
- **Verdict: inconclusive.** The flat -30% can't tell a buy that preceded a 2014 takeover from one that preceded a
  bankruptcy inside the hold. Neither number above can be trusted on its own. Next: date the untestable signals
  (below), then review in-sample again before the holdout.

## 2026-12-15 (late night): untestable signals dated from SEC filing history — rule written BEFORE it is run

This replaces the flat -30% for untestable signals. Written after the in-sample numbers above were seen (so it is a
change to the in-sample booking, and logged as one) but **before the holdout has been run or the new rule has
produced any number**. The four pass conditions and the 2018+ holdout are unchanged.

- **Data:** EDGAR submissions API for each untestable company (all pages): periodic reports (10-K/10-Q and their
  small-business, transition and foreign forms), deregistrations (Forms 15 and 25), merger documents (DEFM14A/C,
  PREM14A/C, SC 14D9, SC TO-T, SC 13E3) and 8-Ks with Item 2.01 or 5.01.
- **End date:** the first Form 15/25 filed on or after the last periodic report (less 30 days); if none, the last
  periodic report + 100 days (the next one never came).
- **Per signal and hold:** a periodic report filed after the exit, or an end date after the exit -> **alive**
  (missing data). End date inside the hold -> **gone**, booked at -30% minus costs (the spec's existing mid-hold rule,
  same as a priced name whose prices stop). No periodic reports at all, or reporting already stopped before the entry
  -> **unknown** (missing data). A Form 25 followed by more periodic reports is an exchange switch, not an end.
- **Merger flag (disclosure only):** a gone signal with merger documents within a year before the end date or an 8-K
  Item 2.01/5.01 within 30 days of it. Counted and printed; it does not change the booking (-30% is harsh for these).
- **Missing data, three bounds printed:** all at -30% (old rule), abnormal 0 before costs (IWM minus round-trip
  costs), and abnormal equal to the period's testable mean. **The verdict uses the middle one (IWM minus costs)**,
  pending the user's confirmation before any holdout run. Reason: the -30% bound is the artifact above, and the
  testable mean is the survivorship-biased number; "no edge, paid costs" is the neutral assumption.
- The breakeven line now moves only the missing-data signals (deaths in the hold stay at -30%).
- The variants log gets a `booking` column (earlier rows: `flat-30`). Rebooking is not a new signal variant, but the
  change itself is a degree of freedom, which is why it is logged here.

## 2026-12-15 (late night): untestable sample priced from Tiingo — pre-registered BEFORE any Tiingo price is pulled

The user declined paid survivorship-free data. Free route: price a random sample of the untestable signals from
Tiingo's free tier (50 requests/hour, 500 unique symbols/month) and combine it with the testable names.
`insider_untestable.py`. In-sample (2006-17) now; the 2018+ holdout gets the identical procedure next month, once,
after the symbol quota resets. The filing-history dating above stays as a cross-check (and supplies merger flags).

- **Sample:** 450 of the in-sample untestable signals with a completed 63-day window, stratified by signal year with
  proportional allocation (largest remainder), seed **20261215**, numpy `default_rng`, drawn once and saved to
  `results/insider_untestable_sample.csv` (the script refuses to redraw). The saved order is shuffled; the first 10
  matched symbols are the smoke test.
- **Smoke test bar:** at least 6 of the first 10 fetched symbols return prices that pass the identity check below.
  Below that, stop and move to the fallback (QuantConnect cloud, free, no export).
- **Symbol matching:** the Form 4 issuer trading symbol must appear in Tiingo's `supported_tickers` as a USD stock
  whose start/end dates cover the signal date (7 days of slack). Two covering listings = ambiguous, unpriced.
- **Identity check:** Tiingo's raw close within 5 days of the insiders' last trade must be within 2/3x to 1.5x of the
  insiders' value-weighted Form 4 price. Otherwise unpriced (a reused ticker or wrong company).
- **Universe screen (same as testable names):** close > $2 and 20-day dollar volume > $250k on the signal date;
  market cap $50M-$2B where SEC shares are known. Where shares are unknown the cap screen is skipped and counted,
  not dropped (dropping would bring back the survivorship this is meant to remove).
- **Outcome:** same entry (next open after the filing), 63-session exit, costs and IWM benchmark as the main test,
  split- and dividend-adjusted prices. **If prices stop inside the hold, book the last close** (not -30%).
- **Combined estimate:** testable mean and sampled-untestable mean, weighted by each group's estimated size in the
  screened universe: testable n; untestable N x (share of the priced sample that passes the screen). The raw 19/81
  weighting is printed too. t = combined mean / bootstrap SE (2,000 draws, same seed; testable names resampled by
  calendar month, the sample within year strata); 95% interval printed.
- **Pass (unchanged thresholds):** combined mean 63-day abnormal > 2% and t > 2. The sampled-untestable mean is
  printed against the breakeven it needs.
- **Inconclusive if** more than 20% of the sample can't be priced.
- **Sensitivities (printed, not the reading):** unpriced sample names at -30% abnormal; names whose prices stopped
  without merger documents at -100%.
- Not covered by the sample: the positive-years and portfolio conditions of the holdout verdict. They need a rule for
  the holdout before it runs (to be logged here then).

## 2026-12-16 (12:15 AM): Tiingo matching amendment — before the smoke test, no sampled name fetched yet

A manual check (LEH, TWTR, SHLDQ for Jan 2008) showed Tiingo files a dead company's whole history under its FINAL
ticker (SHLDQ returned 2008 prices; LEH returned nothing). TWTR's empty answer was a bad probe (2013 IPO). Change to
the symbol-matching rule above, made before any sampled name was fetched:

- Candidates, in order: the Form 4 symbol at the signal, the same with the bankruptcy Q added (or dropped), then every
  other symbol the company used on its Form 4 purchases (latest first), each with/without Q.
- Only candidates with exactly one Tiingo listing covering the signal date count. Up to **2** are requested per signal;
  the first that returns prices AND passes the Form 4 identity check is used. Otherwise unpriced.
- Cost: a signal can use 2 of the 490 monthly symbols, so the full sample may not fit in one month. If the budget runs
  out, the rest is fetched next month before any result is read (the report won't combine until the sample is done).

## 2026-12-16 (11:23 AM ET): insider test, Tiingo-sampled in-sample result — FAILS the bar under every honest booking

User's run of `insider_untestable.py report` (seed 20261215, 450 of 7,475 untestable 2006-17 signals; 261 Tiingo
symbols used). Holdout untouched.

- **Sample status:** priced 140, screened out 117, unpriced 193 (43%: not listed 99, dates don't cover 55, no
  history at the signal 21, Form 4 price mismatch 13, empty 3, ambiguous 2). 45 priced only under a later/final
  ticker. Identity check: 87% of fetched names matched the insiders' own Form 4 price.
- **Vanished names that could be priced:** mean 63-day abnormal vs IWM **+0.84%**, median **-1.95%**. None stopped
  trading inside the hold (they vanished later, as suspected). Compare testable survivors: +4.20%.
- **Combined (reading: unpriced at zero edge):** **+1.27%**, 95% bootstrap interval -0.67% to +3.14%, **t 1.32**.
  Weights 29% testable / 71% untestable (screen pass rate 54%). Raw 19/81 weighting: +0.82%.
- **Bounds:** unpriced left out +1.83%; unpriced at the testable mean +2.83% (the survivorship-biased number);
  unpriced at -30% -8.03%. Stopped-without-merger at -100%: no change (none stopped).
- **Pre-registered reading:** INCONCLUSIVE on coverage (43% unpriced > 20%), and **fail / fail** on mean > 2% and
  t > 2. Only the survivorship-biased bound clears 2%. To clear, the unpriced names would need about +1.4% on
  average, more than the priced vanished names (+0.84%) earned, and t would still sit near 2 at best.
- **Read:** most of the +4.20% on testable names was survivorship. Corrected, small-cap cluster insider buying looks
  like about +1% over IWM per 63 days after costs, not distinguishable from zero. Closing the 43% coverage gap
  (QuantConnect) could at most bring it to the edge of the bar. Recommendation: do not spend the one-shot holdout on
  this spec.
- **DECISION (user, 2026-12-16 11:28 AM ET): stop this spec. The 2018+ holdout stays unused.** Not to be retried
  as-is. The one variant still defensible on prior research (not on these results) is "opportunistic" insiders
  (Cohen, Malloy & Pomorski 2012); it would need its own pre-registration and counts as variant 2.

## 2026-12-16 (9:45 PM ET Dec 15): unpriced booking settled + holdout conditions pre-registered (no 2018+ data touched)

Written while the overnight Tiingo fetch runs. The smoke test gave coverage numbers only (15 of 15 fetched names
matched their Form 4 prices; 35% of the sample has no Tiingo listing). **No return of any sampled name has been
printed or seen.** The 2018+ holdout has not been touched.

**1. Booking of names that stay unpriceable (user's decision):** like IWM minus costs (abnormal 0 before costs,
-1% after the 0.5% each-way small-cap cost). Applies to sample names Tiingo can't price (assumed to pass the universe
screen at the same rate as the priced sample) and to the SEC-dated cross-check. Reason: the flat -30% produced the
fake -100% portfolio, and the testable mean carries the survivorship bias this exercise removes; zero edge is the
honest "we don't know". Bounds printed alongside: -30% raw minus costs, the testable mean, and left out. The >20%
unpriced = INCONCLUSIVE rule stays.

**2. Holdout procedure (2018+, run once, next month after the Tiingo quota resets):** same as in-sample. All
testable names priced; a fresh 450-signal stratified sample of the 2018+ untestable signals (seed 20261215, drawn
once, saved before any fetch), priced through Tiingo with the same matching, identity check, screen and exit rules;
unpriced at zero edge. All four conditions are required:

- **Mean:** combined 63-day abnormal (screen-weighted mixture) > 2%.
- **t:** combined mean / bootstrap SE > 2 (2,000 draws; testable by calendar month, sample within year strata).
- **Positive years (new rule):** for each signal year 2018+ with at least 10 completed events (testable plus
  untestable), the combined year mean = (n_T,y x mean_T,y + N_U,y x p_pass x mean_U,y) / (n_T,y + N_U,y x p_pass).
  p_pass is pooled over the whole sample. mean_U,y is that year's sample mean (unpriced at zero edge) if the year has
  at least 15 sampled signals, otherwise the pooled sample mean. Pass: combined mean > 0 in at least 60% of those years.
- **Portfolio (new rule, simulation):** the spec's max-10 equal-weight portfolio can't run on a sample, so simulate
  it. 500 runs, seed 20261215. In each run, every 2018+ untestable signal enters the event list with probability
  p_pass; its 63-day return is drawn (with replacement) from that signal year's sampled outcomes (pooled if under 15),
  unpriced draws booked at IWM minus costs over that signal's own window. Testable events keep their real returns.
  Positions with no daily prices are marked at entry cost until their exit. Pass: the **median** simulated total
  return beats QQQ buy-and-hold over the same dates. The share of runs beating QQQ is printed too.
- Kill rule unchanged: fail -> this line of work stops. No re-tuning on the holdout.

## 2026-12-15 (night): radar run cleanup after the pivot

The watch view and plan file now print only with `--watchlist`; the footer no longer points at the retired 9:36 routine.
New guard: if Yahoo hasn't posted today's bar yet (happened twice on Dec 15), the run says STALE DATA and saves nothing
(no list, no IV log), so a stale run can't overwrite or pollute the pricing data. `--stale-ok` for market holidays.

## 2026-12-16: options pricing test, pre-registered (radar forecast vs implied move) — written before any straddle has settled

Paper only, whatever it shows. The project guardrail (no options until a base strategy is proven) is not lifted by a
pass. This replaces the kill criteria of "Change 4" (2026-12-15) before any of its data could be scored: the earliest
logged near expiry is Dec 18, so no outcome exists yet. Change 4 and this spec count as ONE test (pricing variant 1).
Any later change to anything below is variant 2 and gets its own entry.

**Question.** Does the radar know something about the size of the coming move that the options market hasn't priced?
Selling options wins on average (implied usually runs above realized: the variance risk premium), so "the short side
made money" proves nothing about the radar. The radar only counts if the names it picks beat trading every name.

### What the logged data can and can't support (read first)

1. **Forecast and straddle measure different things.** `mean_5d` is the expected high-low range over 5 sessions; a
   straddle pays the terminal move |S_T - K|. For a random walk the terminal move averages about half the range, more
   with gaps (earnings), less with intraday reversal, and the ratio isn't measured. So "forecast > implied" in absolute
   terms isn't checkable without a calibration we don't have. **Design choice: rank within each cohort** (the ratio
   cancels between names with the same expiry and earnings status) instead of an absolute threshold.
2. **No wing quotes before today.** A defined-risk short (iron butterfly) needs the long wings' prices, and
   `iv_log.csv` only had the ATM straddle. Pricing wings off Black-Scholes would ignore skew and flatter the short side.
   **Fix in this PR:** `bread/iv.py` now logs wings (strike, bid, ask), one straddle-mid out from the ATM strike, rounded
   outward to a listed strike. **The short side can only use nights logged after this change** (pull before tonight's run).
3. **Live bid/ask only since Dec 15.** Earlier rows have no ask, so they're out.
4. **Evening quotes, morning fills.** The log is the prior close's quotes; a real order goes in the next morning. Handled
   with a 2% fill haircut and an earnings timing rule (below). Still a proxy.
5. **Independence is the binding limit, not row count.** 100 names a night share one market: a calm week makes every
   long straddle lose together. The unit for t-stats is the **expiry week**, not the trade. By mid-January there are
   only ~4-5 usable expiry weeks, two of them holiday weeks. **No verdict is possible in January**; the earlier
   "60-100 events" figure counted trades as if independent, which overstates the evidence.
6. Population is the radar's top 100 (big expected movers, attention stocks), weekly-option names only. A result says
   nothing about other stocks. Early exercise and dividends are ignored (weekly ATM, small effect).

### Rules

**Eligible row** (`iv_log.csv` for the weekly track; `iv_log.csv` + `iv_earn_log.csv` for the earnings track): live
quotes (`quoted` true, straddle bid and ask present), straddle spread (ask - bid) / mid <= 25%, `mean_5d` present,
near expiry h = 4 to 6 NYSE sessions after the log date (monthly-only names drop out). One entry per (ticker, expiry):
the first eligible night. Radar fair move = `mean_5d` x sqrt(h / 5). Signal r = fair move / straddle mid.

**Earnings status** from `next_earnings` / `when`: in window if the report falls after the log date and on or before
expiry. Blank `next_earnings` with `reports_10d` true = unknown, excluded from both tracks. An earnings entry must be
placeable before the report: AMC report on day d+1 or later, BMO on d+2 or later (d = log date); unknown timing needs
d+2 or later.

**Two tracks, ranked separately:**
- **Weekly track:** no earnings in window. Cohort = expiry date. Long = top quintile of r in the cohort, short = bottom quintile.
- **Earnings track:** report in window, one entry per report (the last placeable night). Cohort = report week
  (Mon-Fri). Long = top half of r, short = bottom half (too few events per week for quintiles).

**Trades (per share of underlying):**
- Long straddle: pay ask x 1.02 + $0.0195 (3 contracts x $0.65 / 100). Payoff = |S_T - K| x 0.98 at the expiry close.
  Return = (payoff - cost) / cost.
- Short iron butterfly: credit = straddle bid x 0.98 - call-wing ask - put-wing ask - $0.026 (4 legs). No trade if
  credit <= 0 or a wing is missing (counted and reported). Expiry value = intrinsic of the four legs at the close;
  closing an in-the-money spread costs intrinsic x 1.02 + $0.0065 per leg closed. Return = P&L / max loss, max loss =
  wider wing width - credit.
- **Baseline for each side:** the same trade on every eligible name in the cohort.
- Settle on raw (split-adjusted only if a split happened in the window) closes; a split or delisting in the window drops
  the row and is reported.

**Minimums (else no verdict):** weekly track >= 12 expiry weeks and >= 150 trades in each traded quintile; earnings
track >= 100 placeable reports (>= 50 per half) across >= 5 report weeks.

**One look.** Before the verdict date the scorer prints counts and data quality only (rows, quote coverage, wing
coverage, spread filter drops), never returns or correlations. Verdict date: the first weekend after the
**March 12, 2027** expiry (12 weekly expiries from Dec 24). If a minimum isn't met then, one extension to the
**April 16, 2027** expiry; still short = INCONCLUSIVE, and the line is killed for thin data. Mid-January is a data
quality check only. `straddle_paper.py` now enforces this too: before the verdict date it prints counts, not returns.

### Pass / fail (pre-registered)

| Test | Pass if | Why this bar |
|---|---|---|
| **Information** (each track; gate for that track's trading tests) | Mean within-cohort Spearman correlation between r and realized/implied (abs(S_T - S_0) / straddle mid) > 0 with **t >= 2.0** across cohorts | Spread-free, threshold-free: does the radar rank the misses at all? |
| **Trading** (4 tests: weekly long, weekly short, earnings long, earnings short) | (a) mean return after costs > 0 with **t >= 2.5** across cohorts (2.5 not 2.0: four tries, Bonferroni); (b) beats that side's trade-everything baseline, mean cohort difference > 0 with **t >= 2.0**; (c) mean still > 0 with the 5 best trades removed | (a) beats spreads; (b) it's the radar, not the variance premium; (c) not carried by a few lottery tickets (the insider test's lesson) |

Reported but not gates: per-cohort table, worst cohort, share of P&L from the top 5 trades, short side's worst single
loss vs max loss, mid-fill returns (optimistic bound), the naked short straddle at bid (information only, untradeable
under the guardrail).

**Readings and kills:**
- Information test fails on a track -> that track is dead. No re-tuning of quintiles, horizon, filters, the sqrt
  scaling or the haircut.
- Information passes, no trading test passes -> the radar sees something but not enough to beat costs. Dead for trading.
- Only the trade-everything short baseline makes money -> that's the known variance premium with crash risk, not a
  radar edge. Not a pass; testing it would need its own registration.
- A side passes -> still paper. Next step would be a separately registered paper period with real morning quotes from
  Fidelity, and the no-options guardrail still applies until a base strategy is proven.

Scorer (`pricing_test.py`, with tests on synthetic data) is to be written and merged before the mid-January data check,
implementing exactly these rules; any rule it can't implement as written gets an amendment entry here first.

## 2026-12-18: industry-relative reversal (IRRX), Step 0 pre-check, pre-registered (written before any data is pulled)

**Idea.** Dai, Medhat, Novy-Marx & Rizova (2023): buy last month's losers and sell winners, measured *relative to their
industry*, skipping stocks with earnings news. Reported post-2001 0.58%/mo long-short, t=3.29, gross, nearly as strong
in large caps. Plain reversal is dead post-2001 (0.18%/mo, t=0.62, same paper). Rationale: paid for providing
liquidity to non-informed sellers. Approved by the user 2026-12-18 as the next test.

**Why Step 0 is a proxy.** The Open Source Asset Pricing library does NOT carry an industry-relative reversal signal
(checked its SignalDoc.csv: only plain `STreversal`, `IndMom` 6-month and `IndRetBig`), and its single-stock returns come
from CRSP via WRDS, which we don't use (WRDS terms: academic only). So the check uses free, CRSP-built,
survivorship-free *portfolio* returns (Ken French library; OSAP as a cross-check) and splits plain reversal into its
industry part and its within-industry part:

`STR(t) = alpha + b * INDREV(t) + c * MKT(t) + e`, Newey-West t-stats, 6 lags.

- STR (primary) = French 2x3 size x prior-month sort, **Big-LoPRIOR minus Big-HiPRIOR** (big caps: the only universe he
  could trade). Report only: French ST_Rev (all sizes) and OSAP STreversal value-weighted decile long-short.
- INDREV = French 49 industries (value-weighted): long the 10 with the lowest prior-month return, short the 10 highest,
  equal weight.
- MKT = French Mkt-RF. alpha = the reversal return left after hedging out industry moves = the IRRX proxy.
- Known bias: no earnings-news filter, and the 2x3 sort is coarse, so the proxy should understate IRRX.
- Survivorship: none. French and OSAP portfolios are built from CRSP including delisting returns.

**Periods.** Validity 1964-01 to 2004-12. Test 2005-01 to latest. Recent 2015-01 to latest.

**Gates (primary series only):**
1. Validity: 1964-2004 alpha t >= 2.0. If not, the proxy is blind where the effect is documented -> **INCONCLUSIVE**,
   and we do not build or re-tune the proxy.
2. Test: 2005+ alpha >= **0.25%/mo** with t >= **2.0**. (0.25%/mo is about one month's round-trip cost of a large-cap
   long-short rebalanced monthly; anything below can't survive costs.)
3. Recent: 2015+ alpha > 0.

PASS = all three. Given validity, missing 2 or 3 = **FAIL -> IRRX is killed, not tuned** (no other periods, bar,
size cut, industry count or lag). PASS only earns the next step: a separately pre-registered single-stock backtest on
point-in-time S&P 500 with the SEC 8-K earnings filter, judged against QQQ buy-and-hold after costs and short-term tax.

**Honest prior.** Even a PASS here is a long-short, gross number. Long-only with 3-5 names keeps maybe half of it,
then pays costs and ordinary-income tax. Beating QQQ buy-and-hold on that is unlikely; this check mostly decides
whether the idea deserves the expensive build.

Script: `irrx_precheck.py` (tests: `tests/test_irrx_precheck.py`, synthetic data only). Result: _pending, the user runs it_.

## Big picture so far

No purely technical rule we tested (including daily-bar episodic pivots and the 60-day intraday ORB) beats buying and holding the index
on a risk-adjusted basis once hindsight is removed. That matches the research on simple
technical rules: they're widely known and mostly arbitraged away. Edge for a small account
more likely comes from (1) information work (the scout, measured in the tracker), (2) sizing and
stops that prevent ruin, and (3) taxes and account location.

**Current signals (Dec 11 close):** QQQ is 6.5% below its 200-day SMA (risk off). Rotation holds XLV + XLP (defensive).
