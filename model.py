"""
Robinhood quarterly revenue scenario model.

Forecasts the next four quarters of revenue from public operating KPIs
(platform assets, net deposits) under three interest-rate paths, using a
bootstrap Monte Carlo over Robinhood's own historical quarters.

Run:  python model.py            (uses data/hood_kpis.csv)
      python model.py --sims 20000 --data path/to/file.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
OUT = ROOT / "output"
HORIZON = 4

REQUIRED = [
    "quarter", "funded_customers_m", "total_platform_assets_bn", "net_deposits_bn", "acquired_assets_bn",
    "transaction_revenue_m", "net_interest_revenue_m", "other_revenue_m", "fed_funds_rate_pct",
]

# Change in the fed funds rate (percentage points) applied each forecast quarter.
SCENARIOS = {
    "Rates flat": [0.0] * HORIZON,
    "Easing (-25bp/qtr)": [-0.25] * HORIZON,
    "Tightening (+25bp/qtr)": [0.25] * HORIZON,
}


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df.dropna(subset=REQUIRED).reset_index(drop=True)
    if len(df) < 6:
        raise ValueError(
            f"Only {len(df)} complete quarters in {path.name}. Fill at least 6 from "
            "Robinhood's quarterly earnings releases (see README)."
        )
    return df


def derive_drivers(df: pd.DataFrame) -> pd.DataFrame:
    """Turn reported KPIs into the drivers the forecast uses."""
    d = df.copy()
    prev = d["total_platform_assets_bn"].shift(1)
    d["avg_assets_bn"] = ((d["total_platform_assets_bn"] + prev) / 2).fillna(d["total_platform_assets_bn"])
    avg_assets_m = d["avg_assets_bn"] * 1000

    # Annualized revenue yield on average platform assets, in basis points.
    d["txn_yield_bps"] = d["transaction_revenue_m"] * 4 / avg_assets_m * 1e4
    d["nii_yield_bps"] = d["net_interest_revenue_m"] * 4 / avg_assets_m * 1e4

    # Split asset growth into customer money (net deposits), acquired assets, and market moves.
    d["deposit_rate"] = d["net_deposits_bn"] / prev
    d["market_return"] = (d["total_platform_assets_bn"] - prev - d["net_deposits_bn"] - d["acquired_assets_bn"]) / prev

    d["total_revenue_m"] = d[["transaction_revenue_m", "net_interest_revenue_m", "other_revenue_m"]].sum(axis=1)
    avg_cust = (d["funded_customers_m"] + d["funded_customers_m"].shift(1)) / 2
    d["arpu_annualized"] = d["total_revenue_m"] * 4 / avg_cust.fillna(d["funded_customers_m"])
    # The first row only seeds the lagged calculations (its averages have no prior quarter), so drop it.
    return d.iloc[1:].reset_index(drop=True)


def rate_sensitivity(d: pd.DataFrame):
    """Linear fit: net interest yield (bps) vs. fed funds rate (pct)."""
    slope, intercept = np.polyfit(d["fed_funds_rate_pct"], d["nii_yield_bps"], 1)
    resid = d["nii_yield_bps"] - (intercept + slope * d["fed_funds_rate_pct"])
    return slope, intercept, resid.to_numpy()


def simulate(d: pd.DataFrame, rate_steps, n_sims: int, seed: int, lookback: int = 0) -> np.ndarray:
    """Return an (n_sims, HORIZON) array of simulated quarterly revenue ($M).

    Each simulated quarter resamples one historical quarter as a whole, so market
    return, deposits and trading intensity stay correlated the way they actually were.
    """
    rng = np.random.default_rng(seed)
    hist = d.dropna(subset=["market_return"]).reset_index(drop=True)
    if lookback:  # resample only the most recent quarters (yields drift as the platform scales)
        hist = hist.tail(lookback).reset_index(drop=True)
    slope, intercept, resid = rate_sensitivity(d)

    assets = np.full(n_sims, d["total_platform_assets_bn"].iloc[-1])
    rate = d["fed_funds_rate_pct"].iloc[-1]
    other = d["other_revenue_m"].tail(4).mean()  # held flat; small and not rate-driven
    revenue = np.zeros((n_sims, HORIZON))

    for q in range(HORIZON):
        rate = max(rate + rate_steps[q], 0.0)
        i = rng.integers(0, len(hist), n_sims)
        new_assets = assets * (1 + hist["market_return"].to_numpy()[i] + hist["deposit_rate"].to_numpy()[i])
        avg_assets_m = (assets + new_assets) / 2 * 1000

        txn_bps = hist["txn_yield_bps"].to_numpy()[i]
        nii_bps = intercept + slope * rate + rng.choice(resid, n_sims)
        revenue[:, q] = (txn_bps + np.maximum(nii_bps, 0)) / 1e4 / 4 * avg_assets_m + other
        assets = new_assets
    return revenue


def next_quarters(last: str, n: int):
    year, q = int(last[:4]), int(last[-1])
    labels = []
    for _ in range(n):
        q += 1
        if q > 4:
            year, q = year + 1, 1
        labels.append(f"{year}Q{q}")
    return labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "hood_kpis.csv")
    parser.add_argument("--sims", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--lookback", type=int, default=0, help="Bootstrap only the last N quarters (0 = all)")
    args = parser.parse_args()

    d = derive_drivers(load(args.data))
    OUT.mkdir(exist_ok=True)
    labels = next_quarters(d["quarter"].iloc[-1], HORIZON)
    slope, _, _ = rate_sensitivity(d)

    rows, sims = [], {}
    for name, steps in SCENARIOS.items():
        r = simulate(d, steps, args.sims, args.seed, args.lookback)  # same seed = same market draws
        sims[name] = r
        total = r.sum(axis=1)
        rows.append({
            "scenario": name,
            "next_4q_p10_m": np.percentile(total, 10),
            "next_4q_median_m": np.median(total),
            "next_4q_p90_m": np.percentile(total, 90),
            **{f"{lab}_median_m": np.median(r[:, k]) for k, lab in enumerate(labels)},
        })
    summary = pd.DataFrame(rows).round(0)
    summary.to_csv(OUT / "scenario_summary.csv", index=False)
    d.round(4).to_csv(OUT / "historical_drivers.csv", index=False)

    # Chart 1: history plus fan chart for the flat-rate scenario.
    base = sims["Rates flat"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(d["quarter"], d["total_revenue_m"], marker="o", color="#1f7a4d", label="Reported")
    x = [d["quarter"].iloc[-1]] + labels
    last = d["total_revenue_m"].iloc[-1]
    ax.plot(x, [last] + list(np.median(base, axis=0)), "--", color="#1f7a4d", label="Median forecast")
    ax.fill_between(x, [last] + list(np.percentile(base, 10, axis=0)),
                    [last] + list(np.percentile(base, 90, axis=0)), alpha=0.2, color="#1f7a4d", label="P10-P90")
    ax.set_title("Quarterly revenue: reported and forecast (rates flat)")
    ax.set_ylabel("$ millions")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "revenue_forecast.png", dpi=150)

    # Chart 2: next-4-quarter revenue by rate scenario.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    med = summary["next_4q_median_m"]
    err = [med - summary["next_4q_p10_m"], summary["next_4q_p90_m"] - med]
    ax.bar(summary["scenario"], med, yerr=err, capsize=6, color=["#1f7a4d", "#7fb89a", "#2d4f8a"])
    ax.set_title("Next 4 quarters revenue by rate path (median, P10-P90)")
    ax.set_ylabel("$ millions")
    fig.tight_layout()
    fig.savefig(OUT / "scenario_comparison.png", dpi=150)

    flat = summary.set_index("scenario").loc["Rates flat"]
    ease = summary.set_index("scenario").loc["Easing (-25bp/qtr)"]
    print(summary.to_string(index=False))
    print("\nNumbers for your takeaway (write the sentences yourself):")
    print(f"- Rates flat: next-4Q revenue median ${flat.next_4q_median_m:,.0f}M "
          f"(P10-P90 ${flat.next_4q_p10_m:,.0f}M-${flat.next_4q_p90_m:,.0f}M)")
    print(f"- Easing path vs flat: ${ease.next_4q_median_m - flat.next_4q_median_m:,.0f}M")
    print(f"- Each 1pt of fed funds moves net interest yield ~{slope:.0f} bps of platform assets")
    print(f"- Latest annualized revenue per funded customer: ${d['arpu_annualized'].iloc[-1]:,.0f}")
    print(f"\nOutputs written to {OUT}/")


if __name__ == "__main__":
    main()