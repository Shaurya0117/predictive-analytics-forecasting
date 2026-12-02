"""Export cleaned series, future forecast CSV, Excel workbook, and Markdown summary."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.models import ForecastArtifacts


def export_forecast_reports(
    artifacts: ForecastArtifacts,
    audit: Dict[str, Any],
    processed_dir: str | Path,
    reports_dir: str | Path,
    figures_dir: str | Path,
) -> Dict[str, Path]:
    proc_path = Path(processed_dir)
    rep_path = Path(reports_dir)
    fig_path = Path(figures_dir)
    proc_path.mkdir(parents=True, exist_ok=True)
    rep_path.mkdir(parents=True, exist_ok=True)

    clean_csv = proc_path / "cleaned_historical_series.csv"
    artifacts.cleaned_df.to_csv(clean_csv, index=False)

    forecast_csv = rep_path / "future_forecast.csv"
    artifacts.future_df.to_csv(forecast_csv, index=False)

    audit_df = pd.DataFrame([{"metric": k, "value": v} for k, v in audit.items()])
    excel_file = rep_path / "forecast_report.xlsx"
    with pd.ExcelWriter(excel_file, engine="xlsxwriter") as writer:
        wb = writer.book
        hdr_fmt = wb.add_format({"bold": True, "bg_color": "#1F4E78", "font_color": "white", "border": 1})

        sheets = [
            ("Model_Benchmark", artifacts.metrics_df),
            ("WalkForward_CV", artifacts.cv_metrics_df),
            ("Future_Forecast", artifacts.future_df),
            ("Holdout_Backtest", artifacts.backtest_df),
            ("Feature_Importance", artifacts.feature_importance_df),
            ("Preprocessing_Audit", audit_df),
        ]
        for s_name, s_df in sheets:
            s_df.to_excel(writer, sheet_name=s_name, index=False)
            ws = writer.sheets[s_name]
            for c_idx, col_name in enumerate(s_df.columns):
                ws.write(0, c_idx, col_name, hdr_fmt)
                ws.set_column(c_idx, c_idx, max(len(str(col_name)) + 4, 15))

        f_img = fig_path / "03_future_forecast_intervals.png"
        if f_img.exists():
            writer.sheets["Model_Benchmark"].insert_image("A9", str(f_img), {"x_scale": 0.62, "y_scale": 0.62})

    best_row = artifacts.metrics_df[artifacts.metrics_df["model"] == artifacts.best_model_name].iloc[0]
    fut_total = float(artifacts.future_df["forecast_revenue"].sum())
    fut_avg = float(artifacts.future_df["forecast_revenue"].mean())
    hist_last_avg = float(artifacts.cleaned_df["daily_revenue"].tail(len(artifacts.future_df)).mean())
    growth_pct = ((fut_avg - hist_last_avg) / hist_last_avg) * 100.0 if hist_last_avg > 0 else 0.0

    md_lines = [
        "# Predictive Analytics & Forecasting — Executive Summary",
        "",
        f"**Active Segment:** `{audit['segment']}` | **Span:** `{audit['start_date']}` to `{audit['end_date']}` (`{audit['clean_daily_rows']:,}` days)",
        "",
        "## Data Cleaning & Preprocessing Audit",
        "",
        f"- Raw rows ingested: **{audit['raw_rows']:,}**",
        f"- Duplicate date rows removed: **{audit['duplicates_removed']}**",
        f"- Missing calendar gaps repaired: **{audit['missing_date_gaps_repaired']}**",
        f"- Missing revenue / marketing values imputed: **{audit['missing_revenue_imputed']} / {audit['missing_marketing_imputed']}**",
        f"- Extreme logging spike outliers winsorized (MAD Z > 4.5): **{audit['outliers_winsorized']}**",
        "",
        "## Holdout Model Accuracy Benchmark",
        "",
        "| Model | MAE ($) | RMSE ($) | MAPE (%) | SMAPE (%) | R² | Directional Acc (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in artifacts.metrics_df.iterrows():
        md_lines.append(
            f"| {r['model']} | ${r['MAE']:,.2f} | ${r['RMSE']:,.2f} | {r['MAPE_pct']:.2f}% | "
            f"{r['SMAPE_pct']:.2f}% | {r['R2']:.4f} | {r['Directional_Acc_pct']:.1f}% |"
        )

    md_lines.extend(
        [
            "",
            f"## {len(artifacts.future_df)}-Day Forecast Outlook ({artifacts.best_model_name})",
            "",
            f"- **Champion Model:** `{artifacts.best_model_name}` (`RMSE = ${best_row['RMSE']:,.2f}`, `MAPE = {best_row['MAPE_pct']:.2f}%`, `R² = {best_row['R2']:.4f}`)",
            f"- **Projected {len(artifacts.future_df)}-Day Total Revenue:** **${fut_total:,.2f}** (avg **${fut_avg:,.2f}/day**, `{growth_pct:+.1f}%` vs prior {len(artifacts.future_df)}d baseline).",
        ]
    )

    md_file = rep_path / "forecast_summary.md"
    md_file.write_text("\n".join(md_lines), encoding="utf-8")
    return {"cleaned_csv": clean_csv, "forecast_csv": forecast_csv, "excel": excel_file, "markdown": md_file}
