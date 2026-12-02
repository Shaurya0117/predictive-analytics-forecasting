"""Unit and integration tests for Predictive Analytics Using Historical Data."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.data_generator import generate_historical_timeseries
from src.models import run_forecasting_suite
from src.preprocessing import clean_historical_series
from src.reporting import export_forecast_reports
from src.visualizations import generate_forecast_charts


class TestPredictiveAnalytics(unittest.TestCase):
    def test_cleaning_benchmark_and_forecast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            proc_dir = root / "processed"
            fig_dir = root / "figures"
            rep_dir = root / "reports"

            raw_df = generate_historical_timeseries(raw_dir, start_date="2024-01-01", end_date="2026-06-30", seed=19)
            prep = clean_historical_series(raw_df, segment="Total Enterprise")

            self.assertEqual(int(prep.cleaned_df["daily_revenue"].isna().sum()), 0)
            self.assertGreater(prep.audit["outliers_winsorized"], 0)
            self.assertGreater(prep.audit["missing_date_gaps_repaired"], 0)

            artifacts = run_forecasting_suite(prep.cleaned_df, holdout_days=60, forecast_horizon=45)
            self.assertEqual(len(artifacts.metrics_df), 5)
            self.assertEqual(len(artifacts.future_df), 45)
            self.assertTrue((artifacts.future_df["upper_95"] >= artifacts.future_df["forecast_revenue"]).all())
            self.assertTrue((artifacts.future_df["lower_95"] <= artifacts.future_df["forecast_revenue"]).all())

            best_mape = float(artifacts.metrics_df.iloc[0]["MAPE_pct"])
            self.assertLess(best_mape, 20.0)

            charts = generate_forecast_charts(artifacts, fig_dir)
            self.assertEqual(len(charts), 4)
            for c in charts:
                self.assertTrue(c.exists())

            reports = export_forecast_reports(artifacts, prep.audit, proc_dir, rep_dir, fig_dir)
            self.assertTrue(reports["cleaned_csv"].exists())
            self.assertTrue(reports["forecast_csv"].exists())
            self.assertTrue(reports["excel"].exists())
            self.assertTrue(reports["markdown"].exists())


if __name__ == "__main__":
    unittest.main()
