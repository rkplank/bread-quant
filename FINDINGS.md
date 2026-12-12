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

**Big picture so far:** no purely technical rule we tested beats buying and holding the index
on a risk-adjusted basis once hindsight is removed. That matches the research on simple
technical rules: they're widely known and mostly arbitraged away. Edge for a small account
more likely comes from (1) information work (the scout, measured in the tracker), (2) sizing and
stops that prevent ruin, and (3) taxes and account location.

**Current signals (Dec 11 close):** QQQ is 6.5% below its 200-day SMA (risk off). Rotation holds XLV + XLP (defensive).
