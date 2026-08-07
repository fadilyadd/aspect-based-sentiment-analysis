"""
visualization.py — Plot helper functions
==========================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


def plot_candlestick(
    df: pd.DataFrame,
    title: str = "Candlestick Chart",
    save_path: str = None
) -> go.Figure:
    """Buat candlestick chart interaktif dengan Plotly."""
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        increasing_line_color="#26a69a",
        decreasing_line_color="#ef5350",
        name="OHLCV",
    ))
    fig.update_layout(
        title=title,
        height=500,
        xaxis_rangeslider_visible=False,
        template="plotly_white",
        hovermode="x unified",
    )
    if save_path:
        fig.write_image(save_path)
    return fig


def plot_prediction(
    df_hist: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    predictions: np.ndarray,
    model_name: str = "Model",
    title: str = None,
    save_path: str = None
) -> go.Figure:
    """Plot historical price + future predictions."""
    fig = go.Figure()

    # Historical
    fig.add_trace(go.Scatter(
        x=df_hist.index,
        y=df_hist["Close"],
        mode="lines",
        name="Historis",
        line=dict(color="#2196F3", width=2)
    ))

    # Predictions
    fig.add_trace(go.Scatter(
        x=future_dates,
        y=predictions,
        mode="lines+markers",
        name=f"Prediksi {model_name}",
        line=dict(color="#FF5722", width=2, dash="dash"),
        marker=dict(size=5)
    ))

    fig.update_layout(
        title=title or f"Prediksi Harga — {model_name}",
        height=400,
        template="plotly_white",
        hovermode="x unified",
    )
    if save_path:
        fig.write_image(save_path)
    return fig


def plot_metrics_comparison(
    lstm_metrics: dict,
    prophet_metrics: dict,
    save_path: str = None
) -> go.Figure:
    """Bar chart perbandingan metrik LSTM vs Prophet."""
    metrics = ["MAE", "RMSE", "MAPE"]
    lstm_vals = [lstm_metrics.get(m, 0) for m in metrics]
    prophet_vals = [prophet_metrics.get(m, 0) for m in metrics]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="LSTM", x=metrics, y=lstm_vals,
                         marker_color="#2196F3"))
    fig.add_trace(go.Bar(name="Prophet", x=metrics, y=prophet_vals,
                         marker_color="#FF5722"))

    fig.update_layout(
        title="Perbandingan Metrik: LSTM vs Prophet",
        barmode="group",
        height=400,
        template="plotly_white",
    )
    if save_path:
        fig.write_image(save_path)
    return fig
