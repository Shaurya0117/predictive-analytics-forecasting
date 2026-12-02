# Predictive Analytics Using Historical Data

An end-to-end **Time-Series Cleaning, Regression & Forecasting Platform** built with **Python, Pandas, Scikit-Learn, SciPy, Plotly, Matplotlib, and Streamlit**.

## Key Features Implemented

1. **Historical Data Cleaning & Preprocessing (`src/preprocessing.py`)**
   - Deduplicates corrupted timestamp records and repairs missing calendar gaps via continuous daily reindexing.
   - Detects & winsorizes logging spike outliers using rolling Median Absolute Deviation (`MAD` Z-score > 4.5).
   - Imputes missing values with time-based interpolation and builds strictly leakage-free calendar, Fourier seasonal, lag (`1, 7, 14, 28`), rolling (`7d, 28d, EWM-14`), and exogenous driver features.

2. **Regression & Time-Series Model Suite (`src/models.py`)**
   - Benchmarks **5 distinct models** on an out-of-time chronological holdout + 4-fold `TimeSeriesSplit` CV:
     - **Seasonal Naive (7d Baseline)**
     - **Holt-Winters Triple Exponential Smoothing** (`scipy.optimize.minimize`)
     - **Ridge Regression**
     - **Random Forest Regressor**
     - **HistGradientBoosting Regressor**
   - Evaluates **MAE, RMSE, MAPE %, SMAPE %, R², and Directional Accuracy %**.
   - Produces multi-step future forecasts (30–180 days) with **80% and 95% empirical prediction intervals** and **What-If Marketing/Promo simulation**.

3. **Interactive Forecasting Dashboard & Reports (`app.py`)**
   - Streamlit UI with business segment selector, forecast horizon slider, model override, scenario controls, residual diagnostics, 4 high-res 300-DPI PNG charts, Excel workbook (`outputs/reports/forecast_report.xlsx`), and Markdown summary (`outputs/reports/forecast_summary.md`).

## Quick Start

```bash
pip install -r requirements.txt
python run_pipeline.py --segment "Total Enterprise" --horizon 90
streamlit run app.py
python -m unittest discover -s tests -v
```
