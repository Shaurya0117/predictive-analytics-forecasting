"""Publication-grade 300-DPI Matplotlib charts for Predictive Analytics & Forecasting."""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from src.models import ForecastArtifacts


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)


def _curr_fmt(x: float, _pos: int) -> str:
    return f"${x / 1_000:,.0f}K" if abs(x) >= 1_000 else f"${x:,.0f}"


def generate_forecast_charts(artifacts: ForecastArtifacts, figures_dir: str | Path) -> List[Path]:
    """Create 4 analytical 300-DPI PNG charts for historical cleaning, backtest, forecast & diagnostics."""
    fig_path = Path(figures_dir)
    fig_path.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    cleaned = artifacts.cleaned_df
    backtest = artifacts.backtest_df
    future = artifacts.future_df

    # 1. Historical Cleaned Series + 30-Day Trend & Raw Outliers
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.plot(cleaned["date"], cleaned["daily_revenue"], color="#2c7bb6", alpha=0.55, linewidth=1.0, label="Cleaned Daily Revenue")
    roll30 = cleaned["daily_revenue"].rolling(30, center=True, min_periods=7).mean()
    ax.plot(cleaned["date"], roll30, color="#1f4e78", linewidth=2.4, label="30-Day Centered Trend")
    outliers = cleaned[cleaned["raw_daily_revenue"] > cleaned["daily_revenue"] * 1.5]
    if not outliers.empty:
        ax.scatter(outliers["date"], outliers["raw_daily_revenue"], color="#e74c3c", s=30, zorder=5, label="Raw Spike Outliers (Winsorized)")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(_curr_fmt))
    ax.set_title("Historical Daily Revenue: Cleaned Trend & Outlier Preprocessing", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Daily Revenue ($)", fontweight="bold")
    ax.legend(loc="upper left")
    fig.tight_layout()
    p1 = fig_path / "01_historical_cleaning_and_trend.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved.append(p1)

    # 2. Holdout Model Backtest & RMSE Comparison
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.5, 1.0]})
    ax_l.plot(backtest["date"], backtest["actual_revenue"], color="#111111", linewidth=2.0, label="Actual Revenue")
    top2 = artifacts.metrics_df["model"].head(2).tolist()
    colors = ["#27ae60", "#e67e22"]
    for m_name, clr in zip(top2, colors):
        ax_l.plot(backtest["date"], backtest[m_name], linestyle="--", linewidth=1.8, color=clr, label=m_name)
    ax_l.yaxis.set_major_formatter(mtick.FuncFormatter(_curr_fmt))
    ax_l.set_title(f"{artifacts.holdout_days}-Day Out-of-Time Holdout Backtest", fontsize=12, fontweight="bold")
    ax_l.tick_params(axis="x", rotation=25)
    ax_l.legend(fontsize=8.5)

    m_sorted = artifacts.metrics_df.sort_values("RMSE", ascending=True)
    y_pos = np.arange(len(m_sorted))
    ax_r.barh(y_pos, m_sorted["RMSE"], color=["#27ae60" if i == 0 else "#5dade2" for i in range(len(m_sorted))])
    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels(m_sorted["model"], fontsize=9.5)
    ax_r.invert_yaxis()
    ax_r.set_xlabel("Holdout RMSE ($)")
    ax_r.set_title("Model Accuracy Benchmark (Lower RMSE is Better)", fontsize=12, fontweight="bold")
    for idx, r in m_sorted.reset_index(drop=True).iterrows():
        ax_r.text(r["RMSE"] * 1.01, idx, f"${r['RMSE']:,.0f} ({r['MAPE_pct']:.1f}% MAPE)", va="center", fontsize=8.5)
    ax_r.set_xlim(0, float(m_sorted["RMSE"].max()) * 1.38)

    fig.tight_layout()
    p2 = fig_path / "02_model_backtest_comparison.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    saved.append(p2)

    # 3. Future Forecast with 80% & 95% Prediction Intervals
    fig, ax = plt.subplots(figsize=(12, 5.4))
    hist_tail = cleaned.tail(150)
    ax.plot(hist_tail["date"], hist_tail["daily_revenue"], color="#1f4e78", linewidth=1.6, label="Historical Revenue (Last 150d)")
    ax.plot(future["date"], future["forecast_revenue"], color="#e67e22", linewidth=2.4, label=f"Forecast ({artifacts.best_model_name})")
    ax.fill_between(future["date"], future["lower_95"], future["upper_95"], color="#f39c12", alpha=0.18, label="95% Prediction Interval")
    ax.fill_between(future["date"], future["lower_80"], future["upper_80"], color="#f39c12", alpha=0.35, label="80% Prediction Interval")
    ax.axvline(hist_tail["date"].max(), color="#555555", linestyle=":", linewidth=1.5)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(_curr_fmt))
    ax.set_title(f"{len(future)}-Day Revenue Forecast with Prediction Intervals", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Daily Revenue ($)", fontweight="bold")
    ax.legend(loc="upper left")
    fig.tight_layout()
    p3 = fig_path / "03_future_forecast_intervals.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved.append(p3)

    # 4. Residual Diagnostics & Top Feature Importances
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))
    ax1.hist(backtest["residual"], bins=22, color="#3498db", edgecolor="white", alpha=0.85)
    ax1.axvline(0.0, color="#e74c3c", linestyle="--", linewidth=1.8)
    ax1.set_title(f"Holdout Residual Distribution (std = ${artifacts.residual_std:,.0f})", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Actual - Predicted ($)")
    ax1.set_ylabel("Days")

    top_feats = artifacts.feature_importance_df.head(10)
    y_f = np.arange(len(top_feats))
    ax2.barh(y_f, top_feats["importance"], color="#2ecc71")
    ax2.set_yticks(y_f)
    ax2.set_yticklabels(top_feats["feature"], fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Relative Importance")
    ax2.set_title("Top 10 Predictive Drivers (Random Forest)", fontsize=12, fontweight="bold")

    fig.tight_layout()
    p4 = fig_path / "04_residual_diagnostics_and_importance.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    saved.append(p4)

    return saved
