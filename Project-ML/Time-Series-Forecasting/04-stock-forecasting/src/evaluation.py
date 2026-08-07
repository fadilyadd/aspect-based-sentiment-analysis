"""
evaluation.py — Metrik Evaluasi Model Time Series
==================================================
MAE, RMSE, MAPE, R², dan Backtesting
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Hitung metrik evaluasi regresi.

    Parameters
    ----------
    y_true : np.ndarray
        Nilai aktual
    y_pred : np.ndarray
        Nilai prediksi

    Returns
    -------
    dict
        Dictionary berisi MAE, RMSE, MAPE, R2
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    # MAPE — Hindari division by zero
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    # SMAPE — Symmetric MAPE (alternatif)
    smape = np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred))) * 100

    return {
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4),
        "MAPE": round(float(mape), 4),
        "SMAPE": round(float(smape), 4),
        "R2": round(float(r2), 4),
    }


def backtest(
    df: pd.DataFrame,
    model_type: str,
    window: int = 30,
    forecast_horizon: int = 5
) -> pd.DataFrame:
    """
    Backtesting dengan sliding window.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame dengan kolom 'Close'
    model_type : str
        'lstm' atau 'prophet'
    window : int
        Ukuran window (default: 30 hari)
    forecast_horizon : int
        Berapa hari ke depan diprediksi (default: 5)

    Returns
    -------
    pd.DataFrame
        DataFrame dengankolom: actual, predicted, error
    """
    from lstm_model import predict_lstm, load_lstm_model
    from prophet_model import predict_prophet, load_prophet_model

    results = []

    for i in range(window, len(df) - forecast_horizon):
        train_df = df.iloc[:i].copy()
        actual_future = df["Close"].iloc[i:i + forecast_horizon].values

        try:
            if model_type == "lstm":
                # Ambil model & scaler
                import joblib
                scaler = joblib.load("models/scaler.pkl")
                # Gunakan model langsung (tanpa retrain) — simulasi fast retrain
                from lstm_model import prepare_sequences
                X_train, X_test, y_train, y_test, sc = prepare_sequences(train_df, lookback=60)
                from lstm_model import build_lstm, LSTM_PARAMS
                if LSTM_PARAMS is None:
                    from train import LSTM_PARAMS as LP
                else:
                    LP = LSTM_PARAMS
                # Prediksi
                preds = predict_lstm(train_df, future_days=forecast_horizon)

            elif model_type == "prophet":
                preds = predict_prophet(train_df, future_days=forecast_horizon)

            # Hitung error per step
            for j, (act, pred) in enumerate(zip(actual_future, preds)):
                results.append({
                    "step": j + 1,
                    "actual": act,
                    "predicted": pred,
                    "error": act - pred,
                    "abs_error": abs(act - pred),
                    "pct_error": abs((act - pred) / act) * 100 if act != 0 else 0,
                })

        except Exception:
            continue

    result_df = pd.DataFrame(results)

    if result_df.empty:
        return result_df

    # Aggregate per horizon step
    summary = result_df.groupby("step").agg({
        "actual": "mean",
        "predicted": "mean",
        "error": "mean",
        "abs_error": "mean",
        "pct_error": "mean",
    }).round(4)

    return summary


def evaluate_model(y_true, y_pred) -> dict:
    """Alias untuk calculate_metrics — kompatibilitas."""
    return calculate_metrics(y_true, y_pred)
