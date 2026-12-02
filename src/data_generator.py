"""Synthetic multi-year historical revenue/demand time-series generator with realistic noise & flaws."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


SEGMENTS = {
    "Total Enterprise": {"base": 52000.0, "slope": 28.5, "amp_annual": 9500.0, "noise": 2200.0},
    "E-Commerce": {"base": 31000.0, "slope": 21.0, "amp_annual": 6800.0, "noise": 1650.0},
    "Retail Stores": {"base": 21000.0, "slope": 7.5, "amp_annual": 4100.0, "noise": 1150.0},
}


def generate_historical_timeseries(
    raw_dir: str | Path,
    start_date: str = "2023-06-01",
    end_date: str = "2026-11-30",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate multi-segment historical daily series with trend, seasonality, promos & intentional anomalies."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    dates = pd.date_range(start_date, end_date, freq="D")
    n = len(dates)
    t = np.arange(n, dtype=float)
    doy = dates.day_of_year.to_numpy()
    dow = dates.day_of_week.to_numpy()

    all_frames = []
    for seg_name, cfg in SEGMENTS.items():
        # Exogenous drivers
        promo_active = ((dates.day.isin([1, 15, 28])) | (dates.month.isin([11, 12]) & (dates.day >= 20))).astype(int)
        marketing_spend = (
            cfg["base"] * 0.08
            + 1.8 * t
            + 900.0 * promo_active
            + rng.normal(0, cfg["base"] * 0.015, size=n)
        ).clip(min=500.0)
        price_index = 100.0 + 0.008 * t + 0.8 * np.sin(2 * np.pi * doy / 365.25)

        # Structural signal: trend + annual harmonics + weekly pattern + marketing/promo lift
        annual_season = cfg["amp_annual"] * (
            0.70 * np.sin(2 * np.pi * (doy - 240) / 365.25)
            + 0.35 * np.cos(4 * np.pi * (doy - 310) / 365.25)
        )
        weekly_mult = np.where(dow == 4, 1.12, np.where(dow >= 5, 1.18 if seg_name != "Retail Stores" else 1.24, 0.94))
        holiday_spike = np.where((dates.month == 11) & (dates.day >= 22) & (dates.day <= 29), cfg["base"] * 0.28, 0.0)
        promo_lift = promo_active * (cfg["base"] * 0.14) + 1.45 * (marketing_spend - marketing_spend.mean())

        clean_rev = (
            (cfg["base"] + cfg["slope"] * t + annual_season + holiday_spike + promo_lift) * weekly_mult
            + rng.normal(0, cfg["noise"], size=n)
        ).clip(min=cfg["base"] * 0.25)

        avg_unit_price = 95.0 if seg_name == "E-Commerce" else (115.0 if seg_name == "Total Enterprise" else 82.0)
        units_sold = np.maximum(10, np.round(clean_rev / (avg_unit_price * (price_index / 100.0))).astype(int))

        seg_df = pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "business_segment": seg_name,
                "daily_revenue": np.round(clean_rev, 2),
                "units_sold": units_sold,
                "marketing_spend": np.round(marketing_spend, 2),
                "promo_active": promo_active,
                "price_index": np.round(price_index, 2),
            }
        )

        # Inject realistic raw imperfections for the preprocessing stage to clean:
        # 1) ~1.5% missing daily revenue values, ~1.2% missing marketing_spend
        nan_rev_idx = rng.choice(n, size=max(3, int(n * 0.015)), replace=False)
        nan_mkt_idx = rng.choice(n, size=max(3, int(n * 0.012)), replace=False)
        seg_df.loc[nan_rev_idx, "daily_revenue"] = np.nan
        seg_df.loc[nan_mkt_idx, "marketing_spend"] = np.nan

        # 2) ~0.5% logging spike outliers (not on final 15 days so holdout evaluation stays fair)
        outlier_pool = np.arange(30, n - 120)
        out_idx = rng.choice(outlier_pool, size=max(2, int(n * 0.005)), replace=False)
        seg_df.loc[out_idx, "daily_revenue"] = np.round(seg_df.loc[out_idx, "daily_revenue"].fillna(cfg["base"]) * 3.8, 2)

        # 3) Drop ~1.0% date rows (gaps) and add ~0.6% duplicate timestamp rows
        drop_idx = rng.choice(np.arange(10, n - 120), size=max(2, int(n * 0.01)), replace=False)
        dup_idx = rng.choice(np.arange(10, n - 120), size=max(2, int(n * 0.006)), replace=False)
        dup_rows = seg_df.iloc[dup_idx].copy()
        seg_df = seg_df.drop(index=drop_idx)
        seg_df = pd.concat([seg_df, dup_rows], ignore_index=True)

        all_frames.append(seg_df)

    full_df = pd.concat(all_frames, ignore_index=True).sort_values(["business_segment", "date"]).reset_index(drop=True)
    full_df.to_csv(raw_path / "historical_sales_timeseries.csv", index=False)
    return full_df
