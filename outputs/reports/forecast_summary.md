# Predictive Analytics & Forecasting — Executive Summary

**Active Segment:** `Total Enterprise` | **Span:** `2023-06-01` to `2026-11-30` (`1,279` days)

## Data Cleaning & Preprocessing Audit

- Raw rows ingested: **1,274**
- Duplicate date rows removed: **7**
- Missing calendar gaps repaired: **12**
- Missing revenue / marketing values imputed: **31 / 27**
- Extreme logging spike outliers winsorized (MAD Z > 4.5): **8**

## Holdout Model Accuracy Benchmark

| Model | MAE ($) | RMSE ($) | MAPE (%) | SMAPE (%) | R² | Directional Acc (%) |
|---|---:|---:|---:|---:|---:|---:|
| Ridge Regression | $3,547.29 | $4,426.79 | 3.36% | 3.37% | 0.9103 | 76.4% |
| HistGradientBoosting | $4,965.74 | $6,563.96 | 4.63% | 4.70% | 0.8027 | 78.7% |
| Random Forest | $7,038.47 | $8,932.90 | 6.54% | 6.64% | 0.6345 | 79.8% |
| Holt-Winters (ETS) | $8,085.67 | $11,853.92 | 7.30% | 7.75% | 0.3565 | 65.2% |
| Seasonal Naive (7d) | $12,364.16 | $16,330.79 | 11.40% | 12.44% | -0.2214 | 64.0% |

## 90-Day Forecast Outlook (Ridge Regression)

- **Champion Model:** `Ridge Regression` (`RMSE = $4,426.79`, `MAPE = 3.36%`, `R² = 0.9103`)
- **Projected 90-Day Total Revenue:** **$8,952,584.18** (avg **$99,473.16/day**, `-2.1%` vs prior 90d baseline).