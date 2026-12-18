# Robinhood Revenue Scenario Model

**Question:** How much of Robinhood's next-year revenue depends on interest rates, and how much on customer money and market conditions?

**Takeaway:** Over the next four quarters, Robinhood's revenue is far more sensitive to markets and customer activity than to interest rates. Simulated revenue spans about $1.9B between the 10th and 90th percentiles ($5.5B–$7.3B), while a 100bp easing cycle lowers the median by only about $0.5B, roughly 8%, working through net interest revenue. Each point of fed funds moves net interest yield by about 19 bps of platform assets, so rate cuts are a real but secondary risk to the business.

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/anayassethi-alt/robinhood-revenue-model)

## Approach

1. **Drivers from public KPIs.** Each reported quarter is turned into:
   - transaction revenue yield and net interest yield (annualized bps of average platform assets)
   - asset growth split into net deposits vs. market-driven change
2. **Rate sensitivity.** Linear fit of net interest yield on the fed funds rate.
3. **Bootstrap Monte Carlo (10,000 paths).** Each simulated quarter resamples a whole historical quarter, so market returns, deposits, and trading activity stay correlated the way they actually were. Net interest yield follows the scenario's rate path plus resampled fit error.
4. **Scenarios:** rates flat, easing 25bp per quarter, tightening 25bp per quarter, run on identical market draws so the differences isolate the rate effect.

## Data

`data/hood_kpis.csv` holds 10 quarters (2024Q2-2026Q3), compiled from Robinhood's Q3 2026 earnings presentation and Q2 2024 earnings release at investors.robinhood.com, plus quarterly averages of the monthly effective fed funds rate (FRED series FEDFUNDS).

| Column | Source |
|---|---|
| `funded_customers_m` | Funded Customers, millions (end of quarter) |
| `total_platform_assets_bn` | Total Platform Assets, $B (reported as Assets Under Custody before 2025; same series) |
| `net_deposits_bn` | Net Deposits for the quarter, $B |
| `acquired_assets_bn` | "Acquired assets" line in the Total Platform Assets reconciliation, $B (TradePMR in Q1 2025, Bitstamp in Q2 2025, WonderFi in Q2 2026) |
| `transaction_revenue_m`, `net_interest_revenue_m`, `other_revenue_m` | Revenue by type, $M |
| `fed_funds_rate_pct` | Average of the three monthly FEDFUNDS values in the quarter |

The first row (2024Q2) only seeds the lagged calculations and is dropped from the analysis. Acquired assets are subtracted when computing market returns so acquisitions are not treated as market gains.

## Run

Click the badge above (dependencies install automatically), or locally:

```bash
pip install -r requirements.txt
python model.py                # bootstrap over all history
python model.py --lookback 4   # bootstrap over the last 4 quarters only
```

Writes `output/scenario_summary.csv`, `output/historical_drivers.csv`, `output/revenue_forecast.png`, and `output/scenario_comparison.png`.

## Limitations

- **The headline level is an assumption-driven scenario, not a prediction.** Resampling 2024-2026 quarters implies assets keep compounding at their historical pace (net deposits plus market gains), so the forecast depends heavily on the resampling window: roughly $7.3B over all history, $7.0B over the last 6 quarters, and $6.3B over the last 4, against $5.1B of revenue over the last twelve months. The rate effect (easing vs. flat) is more stable across windows, at about -$0.5B to -$0.6B.
- With only 9 usable quarters, the rate sensitivity is fitted on very few points and moves with other drivers (securities lending, margin growth).
- Total Platform Assets includes adviser-managed assets (TradePMR) that Robinhood does not custody, which slightly distorts revenue yields from 2025 on.

- Net interest revenue is modeled as a yield on total platform assets. In reality it comes from margin balances, cash sweep, and securities lending, which respond to rates differently.
- Other revenue is held flat at its trailing 4-quarter average.
- A short history means the bootstrap can only replay conditions Robinhood has already seen.

## Related

`output/scenario_summary.csv` feeds the year-1 revenue in [robinhood-valuation](https://github.com/anayassethi-alt/robinhood-valuation).