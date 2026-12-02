"""End-to-end CLI pipeline for Predictive Analytics & Forecasting."""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from src.data_generator import generate_historical_timeseries
from src.models import run_forecasting_suite
from src.preprocessing import clean_historical_series
from src.reporting import export_forecast_reports
from src.visualizations import generate_forecast_charts


BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"


def run_pipeline(segment: str = "Total Enterprise", horizon: int = 90, regenerate: bool = False) -> None:
    if regenerate or not (RAW_DIR / "historical_sales_timeseries.csv").exists():
        print("[1/5] Generating multi-year historical revenue dataset with noise & gaps...")
        raw_df = generate_historical_timeseries(RAW_DIR)
    else:
        print("[1/5] Loading historical time-series dataset...")
        raw_df = pd.read_csv(RAW_DIR / "historical_sales_timeseries.csv")

    print(f"[2/5] Cleaning & preprocessing '{segment}' (dedup, gaps, MAD outliers, interpolation)...")
    prep = clean_historical_series(raw_df, segment=segment)
    print(
        f"      Cleaned {prep.audit['raw_rows']:,} raw -> {prep.audit['clean_daily_rows']:,} daily rows "
        f"(outliers winsorized={prep.audit['outliers_winsorized']}, gaps={prep.audit['missing_date_gaps_repaired']})"
    )

    print(f"[3/5] Training & benchmarking 5 models + generating {horizon}-day forecast...")
    artifacts = run_forecasting_suite(prep.cleaned_df, holdout_days=90, forecast_horizon=horizon)

    print("[4/5] Generating 300-DPI Matplotlib forecast & diagnostic charts...")
    figs = generate_forecast_charts(artifacts, FIGURES_DIR)

    print("[5/5] Exporting forecast CSV, Excel report & Markdown summary...")
    reports = export_forecast_reports(artifacts, prep.audit, PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR)

    best_row = artifacts.metrics_df.iloc[0]
    print("\nForecasting pipeline complete!")
    print(f"  Best Model    : {artifacts.best_model_name} (RMSE=${best_row['RMSE']:,.2f}, MAPE={best_row['MAPE_pct']:.2f}%, R2={best_row['R2']:.4f})")
    print(f"  {horizon}d Forecast  : ${artifacts.future_df['forecast_revenue'].sum():,.2f} total projected revenue")
    print(f"  Charts        : {len(figs)} saved in {FIGURES_DIR}")
    print(f"  Reports       : {reports['excel'].name}, {reports['markdown'].name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predictive Analytics CLI Pipeline")
    parser.add_argument("--segment", default="Total Enterprise", choices=["Total Enterprise", "E-Commerce", "Retail Stores"])
    parser.add_argument("--horizon", type=int, default=90, help="Forecast horizon in days (default: 90)")
    parser.add_argument("--regenerate", action="store_true", help="Regenerate historical dataset")
    args = parser.parse_args()
    run_pipeline(segment=args.segment, horizon=args.horizon, regenerate=args.regenerate)


if __name__ == "__main__":
    main()
