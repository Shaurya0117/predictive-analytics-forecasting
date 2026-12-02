"""Interactive Streamlit Predictive Analytics & Forecasting Studio."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_generator import generate_historical_timeseries
from src.models import run_forecasting_suite
from src.preprocessing import clean_historical_series


BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"

st.set_page_config(page_title="Predictive Analytics & Forecasting", page_icon="🔮", layout="wide")


@st.cache_data(show_spinner=False)
def _load_historical_data():
    if not (RAW_DIR / "historical_sales_timeseries.csv").exists():
        generate_historical_timeseries(RAW_DIR)
    return pd.read_csv(RAW_DIR / "historical_sales_timeseries.csv")


def main() -> None:
    st.title("🔮 Predictive Analytics & Time-Series Forecasting")
    st.caption(
        "Automated historical dataset cleaning, regression & exponential-smoothing forecasting, "
        "walk-forward cross-validation, prediction intervals, and scenario planning."
    )

    raw_df = _load_historical_data()

    with st.sidebar:
        st.header("Forecasting Controls")
        segment = st.selectbox("Business Segment", sorted(raw_df["business_segment"].unique().tolist()))
        horizon = st.slider("Forecast Horizon (Days)", min_value=30, max_value=180, value=90, step=15)
        holdout_days = st.slider("Holdout Evaluation Window (Days)", min_value=30, max_value=120, value=90, step=15)
        model_choice = st.selectbox(
            "Forecasting Model",
            ["Auto-Select Best (Lowest RMSE)", "Ridge Regression", "HistGradientBoosting", "Random Forest", "Holt-Winters (ETS)", "Seasonal Naive (7d)"],
        )

        st.divider()
        st.header("What-If Scenario Simulation")
        mkt_mult = st.slider("Future Marketing Spend Multiplier", min_value=0.70, max_value=1.50, value=1.00, step=0.05)
        promo_boost = st.checkbox("Simulate Continuous Promo Campaign", value=False)

    prep = clean_historical_series(raw_df, segment=segment)
    pref_model = None if model_choice == "Auto-Select Best (Lowest RMSE)" else model_choice
    artifacts = run_forecasting_suite(
        prep.cleaned_df,
        holdout_days=holdout_days,
        forecast_horizon=horizon,
        preferred_model=pref_model,
        marketing_multiplier=mkt_mult,
        promo_boost=promo_boost,
    )

    best_row = artifacts.metrics_df[artifacts.metrics_df["model"] == artifacts.best_model_name].iloc[0]
    fut_total = float(artifacts.future_df["forecast_revenue"].sum())
    fut_daily = float(artifacts.future_df["forecast_revenue"].mean())
    hist_daily = float(artifacts.cleaned_df["daily_revenue"].tail(horizon).mean())
    delta_pct = ((fut_daily - hist_daily) / hist_daily) * 100.0 if hist_daily > 0 else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Model", artifacts.best_model_name, f"RMSE: ${best_row['RMSE']:,.0f}")
    c2.metric("Holdout Accuracy", f"{100 - best_row['MAPE_pct']:.2f}%", f"MAPE: {best_row['MAPE_pct']:.2f}% | R²: {best_row['R2']:.3f}")
    c3.metric(f"{horizon}-Day Projected Revenue", f"${fut_total:,.0f}", f"${fut_daily:,.0f}/day avg")
    c4.metric("vs Prior Baseline", f"{delta_pct:+.1f}%", f"Outliers cleaned: {prep.audit['outliers_winsorized']}")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📈 Future Forecast & Scenarios", "🧪 Model Benchmark & Backtest", "🧹 Preprocessing & Diagnostics", "⬇️ Forecast Table & Exports"]
    )

    with tab1:
        hist_tail = artifacts.cleaned_df.tail(180)
        fut = artifacts.future_df

        fig_f = go.Figure()
        fig_f.add_trace(
            go.Scatter(
                x=hist_tail["date"],
                y=hist_tail["daily_revenue"],
                name="Historical Revenue (Cleaned)",
                line=dict(color="#1f4e78", width=2),
            )
        )
        fig_f.add_trace(
            go.Scatter(
                x=fut["date"],
                y=fut["upper_95"],
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_f.add_trace(
            go.Scatter(
                x=fut["date"],
                y=fut["lower_95"],
                fill="tonexty",
                fillcolor="rgba(230, 126, 34, 0.16)",
                line=dict(width=0),
                name="95% Prediction Band",
            )
        )
        fig_f.add_trace(
            go.Scatter(
                x=fut["date"],
                y=fut["upper_80"],
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_f.add_trace(
            go.Scatter(
                x=fut["date"],
                y=fut["lower_80"],
                fill="tonexty",
                fillcolor="rgba(230, 126, 34, 0.30)",
                line=dict(width=0),
                name="80% Prediction Band",
            )
        )
        fig_f.add_trace(
            go.Scatter(
                x=fut["date"],
                y=fut["forecast_revenue"],
                name=f"Forecast ({artifacts.best_model_name})",
                line=dict(color="#d35400", width=2.8),
            )
        )
        fig_f.update_layout(
            title=f"{segment} — {horizon}-Day Revenue Forecast & Confidence Intervals",
            height=470,
            hovermode="x unified",
            yaxis_title="Daily Revenue ($)",
        )
        st.plotly_chart(fig_f, use_container_width=True)

        # Monthly rollup of forecast
        fut_monthly = fut.copy()
        fut_monthly["month"] = fut_monthly["date"].dt.to_period("M").astype(str)
        m_roll = fut_monthly.groupby("month", as_index=False)[["forecast_revenue", "lower_95", "upper_95"]].sum().round(2)
        st.subheader("Projected Monthly Totals")
        st.dataframe(m_roll, use_container_width=True, hide_index=True)

    with tab2:
        bt = artifacts.backtest_df
        fig_bt = go.Figure()
        fig_bt.add_trace(go.Scatter(x=bt["date"], y=bt["actual_revenue"], name="Actual", line=dict(color="#111111", width=2.4)))
        for m_name in artifacts.metrics_df["model"].head(3):
            fig_bt.add_trace(go.Scatter(x=bt["date"], y=bt[m_name], name=m_name, line=dict(width=1.8, dash="dash")))
        fig_bt.update_layout(title=f"Out-of-Time Holdout Comparison ({holdout_days} Days)", height=420, hovermode="x unified")
        st.plotly_chart(fig_bt, use_container_width=True)

        m1, m2 = st.columns(2)
        with m1:
            st.subheader("Holdout Accuracy Metrics")
            st.dataframe(artifacts.metrics_df, use_container_width=True, hide_index=True)
        with m2:
            st.subheader("4-Fold TimeSeriesSplit CV")
            st.dataframe(artifacts.cv_metrics_df, use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Data Cleaning & Preprocessing Audit")
        audit_items = pd.DataFrame([{"Check": k, "Result": str(v)} for k, v in prep.audit.items()])
        st.dataframe(audit_items, use_container_width=True, hide_index=True)

        d1, d2 = st.columns(2)
        with d1:
            fig_res = px.histogram(bt, x="residual", nbins=25, title="Holdout Residual Distribution (Actual - Forecast)")
            st.plotly_chart(fig_res, use_container_width=True)
        with d2:
            fig_imp = px.bar(
                artifacts.feature_importance_df.head(12).iloc[::-1],
                x="importance",
                y="feature",
                orientation="h",
                title="Top Predictive Features (Random Forest)",
            )
            st.plotly_chart(fig_imp, use_container_width=True)

    with tab4:
        st.download_button(
            "⬇️ Download Future Forecast CSV",
            data=artifacts.future_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{segment.lower().replace(' ', '_')}_forecast_{horizon}d.csv",
            mime="text/csv",
        )
        xlsx_path = REPORTS_DIR / "forecast_report.xlsx"
        if xlsx_path.exists():
            st.download_button(
                "⬇️ Download Forecast Benchmark Workbook (.xlsx)",
                data=xlsx_path.read_bytes(),
                file_name="forecast_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        st.dataframe(artifacts.future_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
