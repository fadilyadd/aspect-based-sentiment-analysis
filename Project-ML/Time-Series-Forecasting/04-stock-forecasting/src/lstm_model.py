"""
lstm_model.py — LSTM Neural Network untuk Prediksi Harga Saham
==============================================================
Arsitektur:
  Input(60, 1) → LSTM(50, return_sequences=True) + Dropout(0.2)
              → LSTM(50) + Dropout(0.2)
              → Dense(25, relu)
              → Dense(1)

Data Real Indonesia: BBCA.JK, BBRI.JK, TLKM.JK, UNVR.JK, HMSN.JK
"""

import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# TensorFlow / Keras — handle gracefully jika belum terinstall
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

from evaluation import calculate_metrics
from data_fetcher import get_company_name


def build_lstm(params: dict) -> "tf.keras.Model":
    """Bangun arsitektur LSTM."""
    if not TF_AVAILABLE:
        raise ImportError("TensorFlow belum terinstall. Jalankan: pip install tensorflow")

    model = Sequential([
        LSTM(params["lstm_units_1"], return_sequences=True,
             input_shape=(params["lookback"], 1)),
        Dropout(params["dropout_rate"]),
        LSTM(params["lstm_units_2"], return_sequences=False),
        Dropout(params["dropout_rate"]),
        Dense(params["dense_units"], activation="relu"),
        Dense(1),
    ])

    model.compile(
        optimizer=Adam(learning_rate=params["learning_rate"]),
        loss="mse",
        metrics=["mae"]
    )
    return model


def prepare_sequences(df: pd.DataFrame, lookback: int = 60) -> tuple:
    """
    Siapkan data sekuens untuk LSTM.
    Gunakan kolom 'Close' sebagai target.
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    close_prices = df["Close"].values.reshape(-1, 1)
    scaled = scaler.fit_transform(close_prices)

    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i - lookback:i, 0])
        y.append(scaled[i, 0])

    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    # Time-series split: 80% train, 20% test
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    return X_train, X_test, y_train, y_test, scaler


def train_lstm(
    df: pd.DataFrame,
    params: dict,
    output_dir: str = "models",
    ticker: str = "BBCA.JK",
) -> dict:
    """Pipeline lengkap pelatihan LSTM pada data real."""
    if not TF_AVAILABLE:
        raise ImportError("TensorFlow belum terinstall.")

    os.makedirs(output_dir, exist_ok=True)

    # ── Info Perusahaan ───────────────────────────────────────────────
    company = get_company_name(ticker)
    print(f"\n{'='*65}")
    print(f"  🏛️  LSTM TRAINING — {ticker} ({company})")
    print(f"{'='*65}")
    print(f"  Data        : {len(df):,} baris harga Close")
    print(f"  Rentang     : {df.index[0].date()} → {df.index[-1].date()}")
    print(f"  Lookback    : {params['lookback']} hari")
    print(f"  LSTM Units  : {params['lstm_units_1']} → {params['lstm_units_2']}")
    print(f"  Dropout     : {params['dropout_rate']}")
    print(f"  LR          : {params['learning_rate']}")
    print(f"  Epochs      : {params['epochs']} (dengan EarlyStopping)")
    print(f"  Batch Size  : {params['batch_size']}")
    print(f"{'='*65}")

    # Prepare data
    X_train, X_test, y_train, y_test, scaler = prepare_sequences(
        df, lookback=params["lookback"]
    )
    print(f"  X_train: {X_train.shape}  |  X_test: {X_test.shape}")

    # Save scaler
    scaler_path = os.path.join(output_dir, "scaler.pkl")
    joblib.dump(scaler, scaler_path)

    # Build model
    model = build_lstm(params)

    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor="val_loss", patience=10,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=5, min_lr=1e-6, verbose=1
        ),
    ]

    # Train
    history = model.fit(
        X_train, y_train,
        epochs=params["epochs"],
        batch_size=params["batch_size"],
        validation_split=params["validation_split"],
        callbacks=callbacks,
        verbose=1,
    )

    # Save model
    model_path = os.path.join(output_dir, "lstm_model.h5")
    model.save(model_path)

    # ── Evaluasi pada Test Set ─────────────────────────────────────────
    y_pred_scaled = model.predict(X_test, verbose=0)
    y_pred = scaler.inverse_transform(y_pred_scaled)
    y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))

    metrics = calculate_metrics(y_test_inv.flatten(), y_pred.flatten())

    # ── Tampilkan Metrik Real ──────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  📊 HASIL EVALUASI LSTM — {ticker} ({company})")
    print(f"  {'='*63}")
    print(f"  │  Metrik          │  Nilai               │")
    print(f"  │{'─'*43}│{'─'*23}│")
    print(f"  │  MAE             │  IDR {metrics['MAE']:>17,.4f}  │")
    print(f"  │  RMSE            │  IDR {metrics['RMSE']:>17,.4f}  │")
    print(f"  │  MAPE            │  {metrics['MAPE']:>17,.4f}%  │")
    print(f"  │  SMAPE           │  {metrics['SMAPE']:>17,.4f}%  │")
    print(f"  │  R²              │  {metrics['R2']:>17,.4f}  │")
    print(f"  │{'─'*43}│{'─'*23}│")
    print(f"  │  Harga Test Min  │  IDR {y_test_inv.min():>17,.2f}  │")
    print(f"  │  Harga Test Max  │  IDR {y_test_inv.max():>17,.2f}  │")
    print(f"  │  Harga Test Mean │  IDR {y_test_inv.mean():>17,.2f}  │")
    print(f"  │  Prediksi Min    │  IDR {y_pred.min():>17,.2f}  │")
    print(f"  │  Prediksi Max    │  IDR {y_pred.max():>17,.2f}  │")
    print(f"  {'='*65}")
    print(f"  ✅ Model disimpan  : {model_path}")
    print(f"  ✅ Scaler disimpan: {scaler_path}")
    print(f"{'='*65}\n")

    # Plot training history
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(history.history["loss"], label="Train Loss", color="#1f77b4")
    ax.plot(history.history["val_loss"], label="Val Loss", color="#ff7f0e")
    ax.set_title(f"LSTM Training — {ticker} ({company})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    os.makedirs("reports/figures", exist_ok=True)
    fig.savefig("reports/figures/lstm_training_loss.png", dpi=150, bbox_inches="tight")
    plt.close()

    return metrics


def load_lstm_model(model_path: str = "models/lstm_model.h5") -> "tf.keras.Model":
    """Muat model LSTM dari file .h5."""
    if not TF_AVAILABLE:
        raise ImportError("TensorFlow belum terinstall.")
    return load_model(model_path, compile=False)


def predict_lstm(
    df: pd.DataFrame,
    future_days: int = 30,
    model_path: str = "models/lstm_model.h5",
    scaler_path: str = "models/scaler.pkl"
) -> np.ndarray:
    """Buat prediksi N hari ke depan menggunakan model LSTM."""
    if not TF_AVAILABLE:
        raise ImportError("TensorFlow belum terinstall.")

    model = load_lstm_model(model_path)
    scaler = joblib.load(scaler_path)

    # Ambil sequence terakhir (last `lookback` days)
    lookback = model.input_shape[1]
    last_sequence = df["Close"].values[-lookback:].reshape(-1, 1)
    scaled = scaler.transform(last_sequence)

    predictions = []
    current = scaled.reshape(1, lookback, 1)

    for _ in range(future_days):
        pred = model.predict(current, verbose=0)
        predictions.append(pred[0, 0])
        # Shift window: tambahkan prediksi, hapus elemen pertama
        pred_reshaped = pred.reshape(1, 1, 1)
        current = np.concatenate([current[:, 1:, :], pred_reshaped], axis=1)

    predictions = np.array(predictions).reshape(-1, 1)
    predictions = scaler.inverse_transform(predictions).flatten()
    return predictions


def save_lstm_model(model: "tf.keras.Model", path: str):
    model.save(path)
