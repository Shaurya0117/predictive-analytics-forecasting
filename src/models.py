"""Time-series & regression forecasting models, walk-forward evaluation, and multi-step forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing import build_time_series_features


@dataclass
class ForecastArtifacts:
    cleaned_df: pd.DataFrame
    backtest_df: pd.DataFrame
    metrics_df: pd.DataFrame
    cv_metrics_df: pd.DataFrame
    future_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    best_model_name: str
    holdout_days: int
    residual_std: float


def _smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    denom = np.where(denom == 0, 1.0, denom)
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom) * 100.0)


def _directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0
    true_diff = np.sign(np.diff(y_true))
    pred_diff = np.sign(np.diff(y_pred))
    return float(np.mean(true_diff == pred_diff) * 100.0)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "MAPE_pct": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100.0), 2),
        "SMAPE_pct": round(_smape(y_true, y_pred), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "Directional_Acc_pct": round(_directional_accuracy(y_true, y_pred), 2),
    }


class HoltWintersAdditive:
    """Pure SciPy/NumPy Additive Holt-Winters Triple Exponential Smoothing (weekly period m=7)."""

    def __init__(self, season_len: int = 7) -> None:
        self.m = season_len
        self.alpha = 0.2
        self.beta = 0.05
        self.gamma = 0.2
        self.level = 0.0
        self.trend = 0.0
        self.seasonals: np.ndarray = np.zeros(season_len)

    def _run_filter(self, y: np.ndarray, alpha: float, beta: float, gamma: float) -> Tuple[np.ndarray, float, float, np.ndarray]:
        m = self.m
        n = len(y)
        level = float(np.mean(y[:m]))
        trend = float((np.mean(y[m : 2 * m]) - np.mean(y[:m])) / m) if n >= 2 * m else 0.0
        seasonals = np.array([y[i] - level for i in range(m)], dtype=float)
        fitted = np.zeros(n, dtype=float)

        for t in range(n):
            s_idx = t % m
            pred = level + trend + seasonals[s_idx]
            fitted[t] = pred
            val = y[t]
            last_level = level
            level = alpha * (val - seasonals[s_idx]) + (1.0 - alpha) * (level + trend)
            trend = beta * (level - last_level) + (1.0 - beta) * trend
            seasonals[s_idx] = gamma * (val - level) + (1.0 - gamma) * seasonals[s_idx]

        return fitted, level, trend, seasonals

    def fit(self, y: np.ndarray) -> "HoltWintersAdditive":
        y_arr = np.asarray(y, dtype=float)

        def loss(params: np.ndarray) -> float:
            a, b, g = params
            fitted, _, _, _ = self._run_filter(y_arr, float(a), float(b), float(g))
            return float(np.mean((y_arr[self.m :] - fitted[self.m :]) ** 2))

        res = minimize(
            loss,
            x0=np.array([0.2, 0.02, 0.2]),
            bounds=[(0.02, 0.85), (0.001, 0.3), (0.02, 0.85)],
            method="L-BFGS-B",
        )
        self.alpha, self.beta, self.gamma = [float(x) for x in res.x]
        _, self.level, self.trend, self.seasonals = self._run_filter(y_arr, self.alpha, self.beta, self.gamma)
        return self

    def predict(self, steps: int, start_idx: int) -> np.ndarray:
        preds = np.zeros(steps, dtype=float)
        for h in range(1, steps + 1):
            s_idx = (start_idx + h - 1) % self.m
            preds[h - 1] = self.level + h * self.trend + self.seasonals[s_idx]
        return np.maximum(0.0, preds)


def _recursive_ml_forecast(
    model: Any,
    history_df: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    origin_date: pd.Timestamp,
    feature_cols: List[str],
    marketing_multiplier: float = 1.0,
    promo_days_override: bool = False,
) -> np.ndarray:
    """Generate step-by-step recursive predictions updating lag and rolling features sequentially."""
    rev_buffer = history_df["daily_revenue"].tolist()
    base_mkt = float(history_df["marketing_spend"].tail(28).mean())
    last_price = float(history_df["price_index"].iloc[-1])

    preds: List[float] = []
    for step_idx, dt in enumerate(future_dates):
        t_idx = float((dt - origin_date).days)
        doy = dt.day_of_year
        dow = dt.day_of_week
        is_promo = int(dt.day in (1, 15, 28) or (dt.month in (11, 12) and dt.day >= 20) or promo_days_override)
        mkt_val = (base_mkt + (900.0 if is_promo else 0.0)) * marketing_multiplier
        price_val = last_price + 0.008 * (step_idx + 1)

        arr = np.asarray(rev_buffer, dtype=float)
        row = {
            "time_idx": t_idx,
            "day_of_week": dow,
            "is_weekend": int(dow >= 5),
            "is_friday": int(dow == 4),
            "is_month_end": int(dt.is_month_end),
            "is_q4_peak": int(dt.month == 11 and 22 <= dt.day <= 29),
            "sin_annual_1": float(np.sin(2.0 * np.pi * doy / 365.25)),
            "cos_annual_1": float(np.cos(2.0 * np.pi * doy / 365.25)),
            "sin_annual_2": float(np.sin(4.0 * np.pi * doy / 365.25)),
            "cos_annual_2": float(np.cos(4.0 * np.pi * doy / 365.25)),
            "sin_weekly": float(np.sin(2.0 * np.pi * dow / 7.0)),
            "cos_weekly": float(np.cos(2.0 * np.pi * dow / 7.0)),
            "marketing_spend": mkt_val,
            "promo_active": is_promo,
            "price_index": price_val,
            "lag_1": float(arr[-1]),
            "lag_7": float(arr[-7]),
            "lag_14": float(arr[-14]),
            "lag_28": float(arr[-28]),
            "roll_mean_7": float(np.mean(arr[-7:])),
            "roll_std_7": float(np.std(arr[-7:], ddof=1)) if len(arr) >= 7 else 0.0,
            "roll_mean_28": float(np.mean(arr[-28:])),
            "ewm_14": float(pd.Series(arr[-60:]).ewm(span=14, adjust=False).mean().iloc[-1]),
        }
        X_step = pd.DataFrame([row])[feature_cols]
        y_hat = max(0.0, float(model.predict(X_step)[0]))
        preds.append(y_hat)
        rev_buffer.append(y_hat)

    return np.asarray(preds, dtype=float)


def _build_model_registry(seed: int = 42) -> Dict[str, Any]:
    return {
        "Ridge Regression": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=15.0))]),
        "Random Forest": RandomForestRegressor(n_estimators=180, max_depth=12, min_samples_leaf=4, random_state=seed, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, max_iter=250, random_state=seed),
    }


def run_forecasting_suite(
    cleaned_df: pd.DataFrame,
    holdout_days: int = 90,
    forecast_horizon: int = 90,
    preferred_model: str | None = None,
    marketing_multiplier: float = 1.0,
    promo_boost: bool = False,
    seed: int = 42,
) -> ForecastArtifacts:
    """Train, cross-validate, benchmark, and forecast future trends with confidence intervals."""
    origin_date = cleaned_df["date"].min()
    feat_df, feature_cols = build_time_series_features(cleaned_df, origin_date=origin_date)
    model_df = feat_df.dropna(subset=feature_cols + ["daily_revenue"]).reset_index(drop=True)

    split_idx = len(model_df) - holdout_days
    train_df = model_df.iloc[:split_idx].copy()
    test_df = model_df.iloc[split_idx:].copy()
    y_train = train_df["daily_revenue"].to_numpy()
    y_test = test_df["daily_revenue"].to_numpy()

    # 4-fold TimeSeriesSplit walk-forward CV for ML regression models
    tscv = TimeSeriesSplit(n_splits=4)
    cv_rows = []
    ml_models = _build_model_registry(seed=seed)

    for m_name, m_obj in ml_models.items():
        fold_rmses, fold_mapes = [], []
        X_tr_all = train_df[feature_cols]
        for tr_i, val_i in tscv.split(X_tr_all):
            m_clone = _build_model_registry(seed=seed)[m_name]
            m_clone.fit(X_tr_all.iloc[tr_i], y_train[tr_i])
            val_pred = m_clone.predict(X_tr_all.iloc[val_i])
            fold_rmses.append(float(root_mean_squared_error(y_train[val_i], val_pred)))
            fold_mapes.append(float(mean_absolute_percentage_error(y_train[val_i], val_pred) * 100.0))
        cv_rows.append(
            {
                "model": m_name,
                "cv_mean_rmse": round(float(np.mean(fold_rmses)), 2),
                "cv_std_rmse": round(float(np.std(fold_rmses)), 2),
                "cv_mean_mape_pct": round(float(np.mean(fold_mapes)), 2),
            }
        )
    cv_metrics_df = pd.DataFrame(cv_rows).sort_values("cv_mean_rmse").reset_index(drop=True)

    # Holdout Evaluation across all 5 models (Baseline + Time-Series + Regression/ML)
    preds_map: Dict[str, np.ndarray] = {}

    # 1. Seasonal Naive (repeats last 7-day cycle from end of train)
    naive_cycle = y_train[-7:]
    preds_map["Seasonal Naive (7d)"] = np.array([naive_cycle[i % 7] for i in range(len(test_df))], dtype=float)

    # 2. Holt-Winters Triple Exponential Smoothing
    hw = HoltWintersAdditive(season_len=7).fit(y_train)
    preds_map["Holt-Winters (ETS)"] = hw.predict(steps=len(test_df), start_idx=len(y_train))

    # 3-5. Regression / ML Models evaluated with multi-step recursive forecasting on holdout
    # (True honest multi-step backtest rather than leaky 1-step teacher forcing!)
    for m_name, m_obj in ml_models.items():
        m_obj.fit(train_df[feature_cols], y_train)
        preds_map[m_name] = _recursive_ml_forecast(
            m_obj,
            history_df=train_df,
            future_dates=pd.DatetimeIndex(test_df["date"]),
            origin_date=origin_date,
            feature_cols=feature_cols,
        )

    metric_rows = []
    for m_name, y_hat in preds_map.items():
        row = {"model": m_name}
        row.update(_compute_metrics(y_test, y_hat))
        metric_rows.append(row)
    metrics_df = pd.DataFrame(metric_rows).sort_values("RMSE").reset_index(drop=True)

    best_model_name = (
        preferred_model
        if preferred_model and preferred_model in preds_map
        else str(metrics_df.iloc[0]["model"])
    )

    backtest_df = test_df[["date", "daily_revenue"]].rename(columns={"daily_revenue": "actual_revenue"}).copy()
    for m_name, y_hat in preds_map.items():
        backtest_df[m_name] = np.round(y_hat, 2)
    backtest_df["best_pred"] = backtest_df[best_model_name]
    backtest_df["residual"] = np.round(backtest_df["actual_revenue"] - backtest_df["best_pred"], 2)

    residual_std = float(np.std(backtest_df["residual"], ddof=1))

    # Feature importance from Random Forest trained on full cleaned dataset
    rf_full = _build_model_registry(seed=seed)["Random Forest"]
    rf_full.fit(model_df[feature_cols], model_df["daily_revenue"])
    feature_importance_df = (
        pd.DataFrame({"feature": feature_cols, "importance": np.round(rf_full.feature_importances_, 4)})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # Refit chosen model on FULL cleaned dataset & forecast future_horizon days ahead
    last_date = cleaned_df["date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=forecast_horizon, freq="D")

    if best_model_name == "Seasonal Naive (7d)":
        cycle = cleaned_df["daily_revenue"].to_numpy()[-7:]
        fut_preds = np.array([cycle[i % 7] for i in range(forecast_horizon)], dtype=float)
    elif best_model_name == "Holt-Winters (ETS)":
        hw_full = HoltWintersAdditive(season_len=7).fit(cleaned_df["daily_revenue"].to_numpy())
        fut_preds = hw_full.predict(steps=forecast_horizon, start_idx=len(cleaned_df))
    else:
        chosen_reg = _build_model_registry(seed=seed)[best_model_name]
        chosen_reg.fit(model_df[feature_cols], model_df["daily_revenue"])
        fut_preds = _recursive_ml_forecast(
            chosen_reg,
            history_df=cleaned_df,
            future_dates=future_dates,
            origin_date=origin_date,
            feature_cols=feature_cols,
            marketing_multiplier=marketing_multiplier,
            promo_days_override=promo_boost,
        )

    horizon_scale = 1.0 + 0.035 * np.sqrt(np.arange(forecast_horizon))
    sigma_h = residual_std * horizon_scale
    future_df = pd.DataFrame(
        {
            "date": future_dates,
            "forecast_revenue": np.round(fut_preds, 2),
            "lower_80": np.round(np.maximum(0.0, fut_preds - 1.2816 * sigma_h), 2),
            "upper_80": np.round(fut_preds + 1.2816 * sigma_h, 2),
            "lower_95": np.round(np.maximum(0.0, fut_preds - 1.96 * sigma_h), 2),
            "upper_95": np.round(fut_preds + 1.96 * sigma_h, 2),
        }
    )

    return ForecastArtifacts(
        cleaned_df=cleaned_df,
        backtest_df=backtest_df,
        metrics_df=metrics_df,
        cv_metrics_df=cv_metrics_df,
        future_df=future_df,
        feature_importance_df=feature_importance_df,
        best_model_name=best_model_name,
        holdout_days=holdout_days,
        residual_std=round(residual_std, 2),
    )
