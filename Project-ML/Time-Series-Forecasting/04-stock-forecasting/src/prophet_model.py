"""
prophet_model.py — Facebook Prophet untuk Prediksi Harga Saham
==============================================================
"""

import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from prophet import Prophet

from feature_engineering import add_prophet_features
from evaluation import calculate_metrics


def build_prophet(params: dict) -> Prophet:
    """Bangun model Prophet."""
    model = Prophet(
        yearly_seasonality=params.get("yearly_seasonality", True),
        weekly_seasonality=params.get("weekly_seasonality", True),
        daily_seasonality=params.get("daily_seasonality", False),
        changepoint_prior_scale=params.get("changepoint_prior_scale", 0.05),
        seasonality_mode=params.get("seasonality_mode", "multiplicative"),
    )
    return model


def train_prophet(
    df: pd.DataFrame,
    params: dict,
    output_dir: str = "models"
) -> dict:
    """Pipeline lengkap pelatihan Prophet."""
    os.makedirs(output_dir, exist_ok=True)

    # Format untuk Prophet
    prophet_df = add_prophet_features(df)

    # Split: 80% train, 20% test
    split_idx = int(len(prophet_df) * 0.8)
    train_df = prophet_df.iloc[:split_idx]
    test_df = prophet_df.iloc[split_idx:]

    # Build & train
    model = build_prophet(params)
    model.fit(train_df)

    # Save model
    model_path = os.path.join(output_dir, "prophet_model.pkl")
    joblib.dump(model, model_path)

    # Predict on test period
    forecast = model.predict(test_df[["ds"]])

    # Metrics
    y_true = test_df["y"].values
    y_pred = forecast["yhat"].values

    metrics = calculate_metrics(y_true, y_pred)

    # Plot forecast
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(train_df["ds"], train_df["y"], label="Train", color="#2196F3")
    ax.plot(test_df["ds"], test_df["y"], label="Actual", color="#1f77b4", linewidth=2)
    ax.plot(test_df["ds"], forecast["yhat"], label="Forecast", color="#FF5722",
            linewidth=2, linestyle="--")
    ax.fill_between(test_df["ds"],
                    forecast["yhat_lower"], forecast["yhat_upper"],
                    alpha=0.15, color="#FF5722", label="Confidence Interval")
    ax.set_title(f"Prophet Forecast — MAE: {metrics['MAE']:.2f} | MAPE: {metrics['MAPE']:.2f}%")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Harga")
    ax.legend()
    os.makedirs("reports/figures", exist_ok=True)
    fig.savefig("reports/figures/prophet_forecast.png", dpi=150, bbox_inches="tight")
    plt.close()

    return metrics


def load_prophet_model(model_path: str = "models/prophet_model.pkl") -> Prophet:
    """Muat model Prophet dari file .pkl."""
    return joblib.load(model_path)


def predict_prophet(
    df: pd.DataFrame,
    future_days: int = 30,
    model_path: str = "models/prophet_model.pkl"
) -> np.ndarray:
    """Buat prediksi N hari ke depan menggunakan Prophet."""
    model = load_prophet_model(model_path)

    future = model.make_future_dataframe(periods=future_days, freq="B")
    forecast = model.predict(future)

    # Ambil hanya future predictions
    last_date = df.index[-1]
    future_forecast = forecast[forecast["ds"] > pd.Timestamp(last_date)]
    return future_forecast["yhat"].values[:future_days]
