"""Historical time-series cleaning, outlier handling, gap repair, and leakage-free feature engineering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


LAG_PERIODS = [1, 7, 14, 28]


@dataclass
class PreprocessingResult:
    cleaned_df: pd.DataFrame
    audit: Dict[str, Any]


def clean_historical_series(
    raw_df: pd.DataFrame,
    segment: str = "Total Enterprise",
) -> PreprocessingResult:
    """Deduplicate dates, repair missing calendar gaps, winsorize spike outliers, and impute NaNs."""
    df = raw_df.copy()
    if "business_segment" in df.columns:
        df = df[df["business_segment"] == segment].copy()

    raw_rows = len(df)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")

    dup_count = int(df.duplicated(subset=["date"]).sum())
    df = df.drop_duplicates(subset=["date"], keep="first").set_index("date")

    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="D")
    missing_gap_days = int(len(full_idx) - len(df))
    df = df.reindex(full_idx)
    df.index.name = "date"
    df["business_segment"] = segment

    df["raw_daily_revenue"] = df["daily_revenue"].copy()
    missing_rev_before = int(df["daily_revenue"].isna().sum())
    missing_mkt_before = int(df["marketing_spend"].isna().sum()) if "marketing_spend" in df.columns else 0

    # Fill exogenous drivers before outlier detection
    if "promo_active" in df.columns:
        df["promo_active"] = df["promo_active"].fillna(0).astype(int)
    else:
        df["promo_active"] = 0

    if "marketing_spend" in df.columns:
        df["marketing_spend"] = df["marketing_spend"].interpolate(method="time").bfill().ffill()
    else:
        df["marketing_spend"] = 0.0

    if "price_index" in df.columns:
        df["price_index"] = df["price_index"].interpolate(method="time").bfill().ffill()
    else:
        df["price_index"] = 100.0

    # Rolling MAD outlier detection & winsorization
    roll_med = df["daily_revenue"].rolling(29, center=True, min_periods=7).median()
    resid = (df["daily_revenue"] - roll_med).abs()
    mad = resid.rolling(29, center=True, min_periods=7).median().bfill().ffill()
    mad = mad.replace(0, resid.median() if resid.median() > 0 else 1.0)
    z_robust = 0.6745 * resid / mad

    outlier_mask = (z_robust > 4.5) & df["daily_revenue"].notna()
    outliers_capped = int(outlier_mask.sum())
    upper_cap = roll_med + 3.5 * (mad / 0.6745)
    lower_cap = np.maximum(0.0, roll_med - 3.5 * (mad / 0.6745))
    df.loc[outlier_mask, "daily_revenue"] = np.clip(
        df.loc[outlier_mask, "daily_revenue"],
        lower_cap.loc[outlier_mask],
        upper_cap.loc[outlier_mask],
    )

    # Interpolate missing revenue values smoothly using time interpolation
    df["daily_revenue"] = df["daily_revenue"].interpolate(method="time").bfill().ffill().round(2)

    if "units_sold" in df.columns:
        df["units_sold"] = df["units_sold"].interpolate(method="time").bfill().ffill().round().astype(int)
    else:
        df["units_sold"] = np.round(df["daily_revenue"] / 100.0).astype(int)

    cleaned = df.reset_index()
    audit = {
        "segment": segment,
        "raw_rows": raw_rows,
        "duplicates_removed": dup_count,
        "missing_date_gaps_repaired": missing_gap_days,
        "missing_revenue_imputed": missing_rev_before,
        "missing_marketing_imputed": missing_mkt_before,
        "outliers_winsorized": outliers_capped,
        "clean_daily_rows": len(cleaned),
        "start_date": str(cleaned["date"].min().date()),
        "end_date": str(cleaned["date"].max().date()),
    }
    return PreprocessingResult(cleaned_df=cleaned, audit=audit)


def build_time_series_features(df: pd.DataFrame, origin_date: pd.Timestamp | None = None) -> Tuple[pd.DataFrame, List[str]]:
    """Create calendar, Fourier seasonal, lag, rolling, and exogenous regression features without target leakage."""
    out = df.copy().sort_values("date").reset_index(drop=True)
    origin = origin_date if origin_date is not None else out["date"].min()
    out["time_idx"] = (out["date"] - origin).dt.days.astype(float)

    doy = out["date"].dt.day_of_year.to_numpy()
    dow = out["date"].dt.day_of_week.to_numpy()
    out["day_of_week"] = dow
    out["is_weekend"] = (dow >= 5).astype(int)
    out["is_friday"] = (dow == 4).astype(int)
    out["is_month_end"] = out["date"].dt.is_month_end.astype(int)
    out["is_q4_peak"] = ((out["date"].dt.month == 11) & (out["date"].dt.day >= 22) & (out["date"].dt.day <= 29)).astype(int)

    out["sin_annual_1"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["cos_annual_1"] = np.cos(2.0 * np.pi * doy / 365.25)
    out["sin_annual_2"] = np.sin(4.0 * np.pi * doy / 365.25)
    out["cos_annual_2"] = np.cos(4.0 * np.pi * doy / 365.25)
    out["sin_weekly"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["cos_weekly"] = np.cos(2.0 * np.pi * dow / 7.0)

    # Strictly causal shifted lags & rolling stats
    for lag in LAG_PERIODS:
        out[f"lag_{lag}"] = out["daily_revenue"].shift(lag)

    shifted = out["daily_revenue"].shift(1)
    out["roll_mean_7"] = shifted.rolling(7).mean()
    out["roll_std_7"] = shifted.rolling(7).std().fillna(0.0)
    out["roll_mean_28"] = shifted.rolling(28).mean()
    out["ewm_14"] = shifted.ewm(span=14, adjust=False).mean()

    feature_cols = [
        "time_idx",
        "day_of_week",
        "is_weekend",
        "is_friday",
        "is_month_end",
        "is_q4_peak",
        "sin_annual_1",
        "cos_annual_1",
        "sin_annual_2",
        "cos_annual_2",
        "sin_weekly",
        "cos_weekly",
        "marketing_spend",
        "promo_active",
        "price_index",
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "roll_mean_7",
        "roll_std_7",
        "roll_mean_28",
        "ewm_14",
    ]
    return out, feature_cols
