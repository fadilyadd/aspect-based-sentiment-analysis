"""
feature_engineering.py — Hitung indikator teknikal
===================================================
"""

import numpy as np
import pandas as pd


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tambahkan indikator teknikal ke DataFrame harga.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame OHLCV. Harus punya kolom: High, Low, Close, Volume.

    Returns
    -------
    pd.DataFrame
        DataFrame dengan kolom tambahan: SMA_20, SMA_50, EMA_20,
        RSI, MACD, MACD_signal, MACD_hist, BB_upper, BB_middle,
        BB_lower, Volume_SMA
    """
    df = df.copy()

    # ── Simple Moving Average (SMA) ────────────────────────────────────────
    df["SMA_20"] = df["Close"].rolling(window=20).mean()
    df["SMA_50"] = df["Close"].rolling(window=50).mean()

    # ── Exponential Moving Average (EMA) ──────────────────────────────────
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()

    # ── RSI (Relative Strength Index) — 14 day ────────────────────────────
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()

    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # ── MACD (12, 26, 9) ─────────────────────────────────────────────────
    ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema_12 - ema_26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_hist"] = df["MACD"] - df["MACD_signal"]

    # ── Bollinger Bands (20-day, 2σ) ──────────────────────────────────────
    sma_20 = df["Close"].rolling(window=20).mean()
    std_20 = df["Close"].rolling(window=20).std()
    df["BB_upper"] = sma_20 + (2 * std_20)
    df["BB_middle"] = sma_20
    df["BB_lower"] = sma_20 - (2 * std_20)
    df["BB_bandwidth"] = (df["BB_upper"] - df["BB_lower"]) / sma_20
    df["BB_pctb"] = (df["Close"] - df["BB_lower"]) / (df["BB_upper"] - df["BB_lower"])

    # ── Volume SMA ────────────────────────────────────────────────────────
    df["Volume_SMA"] = df["Volume"].rolling(window=20).mean()

    # ── Daily Return ─────────────────────────────────────────────────────
    df["Return"] = df["Close"].pct_change()

    # ── Momentum (10-day) ────────────────────────────────────────────────
    df["Momentum_10"] = df["Close"] - df["Close"].shift(10)

    # Drop NaN rows
    df.dropna(inplace=True)

    return df


def add_prophet_features(df: pd.DataFrame) -> pd.DataFrame:
    """Format DataFrame untuk Prophet (ds, y columns)."""
    prophet_df = pd.DataFrame()
    prophet_df["ds"] = df.index
    prophet_df["y"] = df["Close"].values
    return prophet_df
