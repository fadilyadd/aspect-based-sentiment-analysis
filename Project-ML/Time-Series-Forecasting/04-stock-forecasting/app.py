"""
app.py — Streamlit Dashboard: Stock Price Forecasting
======================================================
Mendukung: LSTM, Prophet, Ensemble | Ticker: BBCA.JK, AAPL, dll.

Jalankan:
    streamlit run app.py --server.port 8501 --server.headless true
"""

import sys
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import yfinance as yf

# ── Project setup ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_fetcher import fetch_stock_data, get_company_name, get_company_info
from data_fetcher import INDONESIAN_TICKERS
from feature_engineering import add_technical_indicators
from lstm_model import load_lstm_model, predict_lstm
from prophet_model import load_prophet_model, predict_prophet


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG & CUSTOM CSS
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="📈 Stock Price Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 800;
        color: #1f77b4;
        margin-bottom: 0.25rem;
    }
    .stMetric {
        background: #f0f2f6;
        padding: 0.75rem;
        border-radius: 0.5rem;
        border: 1px solid #e0e0e0;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.6rem;
        font-weight: 700;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.5rem 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Pengaturan")
    st.divider()

    # Ticker input — Indonesian stock picker
    INDO_OPTIONS = list(INDONESIAN_TICKERS.keys())
    ticker_labels = [f"{t} — {INDONESIAN_TICKERS[t]['nama']}" for t in INDO_OPTIONS]

    selected_label = st.selectbox(
        "📌 Saham Indonesia",
        options=ticker_labels,
        index=0,
        format_func=lambda x: x.split(" — ")[0],
        help="Pilih saham blue-chip Indonesia dari Yahoo Finance"
    )
    ticker = selected_label.split(" — ")[0]

    # Show company name
    info = get_company_info(ticker)
    if info:
        st.caption(f"**{info['nama']}**")
        st.caption(f"🏢 Sektor: {info['sektor']}")

    # Generic ticker fallback
    st.markdown("—atau ketik ticker manual—")
    custom_ticker = st.text_input(
        "📌 Ticker Manual",
        value="",
        placeholder="AAPL, MSFT, GOOGL...",
    ).upper().strip()
    if custom_ticker:
        ticker = custom_ticker

    # Period selector
    period = st.selectbox(
        "📅 Rentang Data",
        options=["1mo", "3mo", "6mo", "1y", "2y", "5y"],
        index=4,
        help="Rentang data historis yang akan diambil dari Yahoo Finance"
    )

    # Model selector
    st.markdown("**🤖 Model Prediksi**")
    model_choice = st.radio(
        "Pilih model:",
        options=["LSTM", "Prophet", "Ensemble (Rata-rata)"],
        index=0,
        label_visibility="collapsed",
    )

    st.divider()

    # Info
    st.markdown("### ℹ️ Info")
    st.caption(f"**Proyek:** Stock Price Forecasting")
    st.caption(f"**Pembuat:** Fadil Iyad Rofid")
    st.caption(f"**Tahun:** 2026")
    st.caption(f"**Versi:** 1.0.0")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN HEADER
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown(
    f'<p class="main-header">📈 Prediksi Harga Saham — {ticker}</p>',
    unsafe_allow_html=True
)
# Show company name for Indonesian stocks
company_name = get_company_name(ticker)
if company_name != ticker:
    st.markdown(f"**{company_name}**", unsafe_allow_html=True)
st.markdown(
    f"Model: **{model_choice}** · "
    f"Data: **{ticker}** · "
    f"Periode: **{period}** · "
    f"Update: **{datetime.now().strftime('%d %b %Y, %H:%M')}**"
)
st.divider()


# ═══════════════════════════════════════════════════════════════════════════════
# LOAD DATA (cached 1 hour)
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_data(ttl=3600, show_spinner="Memuat data dari Yahoo Finance...")
def load_data(ticker: str, period: str) -> pd.DataFrame:
    df = fetch_stock_data(ticker=ticker, period=period)
    return df


try:
    df = load_data(ticker, period)
    df_ta = add_technical_indicators(df.copy())

    col_info1, col_info2, col_info3 = st.columns(3)
    with col_info1:
        st.success(f"✅ Data {ticker} dimuat — {len(df):,} baris · {df.index[0].date()} → {df.index[-1].date()}")
    with col_info2:
        st.info(f"📊 Kolom tersedia: {len(df.columns)} OHLCV + {len(df_ta.columns) - len(df.columns)} teknikal")
    with col_info3:
        currency = "IDR" if ".JK" in ticker else "USD"
        st.info(f"💱 Mata uang: {currency}")

except Exception as e:
    st.error(f"❌ Gagal memuat data: {e}")
    st.info("💡 Pastikan ticker valid di Yahoo Finance dan koneksi internet aktif.")
    st.stop()


# ═══════════════════════════════════════════════════════════════════════════════
# KEY METRICS ROW
# ═══════════════════════════════════════════════════════════════════════════════
latest = df["Close"].iloc[-1]
prev = df["Close"].iloc[-2]
change = latest - prev
change_pct = (change / prev) * 100

high_52w = df["High"].tail(252).max()
low_52w = df["Low"].tail(252).min()
vol_avg_20 = df["Volume"].tail(20).mean()
rsi_val = df_ta["RSI"].iloc[-1] if "RSI" in df_ta.columns else None

m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)

with m_col1:
    st.metric(
        "Harga Terakhir",
        f"{latest:,.2f}",
        delta=f"{change:+.2f} ({change_pct:+.2f}%)",
        delta_color="normal"
    )
with m_col2:
    st.metric("52-Week High", f"{high_52w:,.2f}")
with m_col3:
    st.metric("52-Week Low", f"{low_52w:,.2f}")
with m_col4:
    st.metric("Volume Rata-rata (20d)", f"{vol_avg_20:,.0f}")
with m_col5:
    if rsi_val is not None:
        rsi_status = "🟢 Oversold" if rsi_val < 30 else "🔴 Overbought" if rsi_val > 70 else "🟡 Netral"
        st.metric(f"RSI (14)", f"{rsi_val:.1f}", delta=rsi_status)
    else:
        st.metric("RSI (14)", "N/A")

st.divider()


# ═══════════════════════════════════════════════════════════════════════════════
# CANDLESTICK CHART
# ═══════════════════════════════════════════════════════════════════════════════
st.subheader("🕯️ Candlestick Chart dengan Moving Averages")

fig_candle = go.Figure()

# Candlestick
fig_candle.add_trace(go.Candlestick(
    x=df.index,
    open=df["Open"],
    high=df["High"],
    low=df["Low"],
    close=df["Close"],
    name="OHLCV",
    increasing_line_color="#26a69a",
    decreasing_line_color="#ef5350",
    increasing_fillcolor="#26a69a",
    decreasing_fillcolor="#ef5350",
))

# SMA overlays
for col, color, name in [
    ("SMA_20", "#2196F3", "SMA 20"),
    ("SMA_50", "#FF9800", "SMA 50"),
    ("EMA_20", "#9C27B0", "EMA 20"),
]:
    if col in df_ta.columns:
        fig_candle.add_trace(go.Scatter(
            x=df_ta.index, y=df_ta[col],
            mode="lines", name=name,
            line=dict(color=color, width=1.8)
        ))

# Bollinger Bands
if "BB_upper" in df_ta.columns and "BB_lower" in df_ta.columns:
    fig_candle.add_trace(go.Scatter(
        x=df_ta.index, y=df_ta["BB_upper"],
        mode="lines", name="BB Upper",
        line=dict(color="#9E9E9E", width=1, dash="dot")
    ))
    fig_candle.add_trace(go.Scatter(
        x=df_ta.index, y=df_ta["BB_lower"],
        mode="lines", name="BB Lower",
        line=dict(color="#9E9E9E", width=1, dash="dot"),
        fill="tonextx", fillcolor="rgba(158,158,158,0.05)"
    ))

fig_candle.update_layout(
    height=520,
    xaxis_rangeslider_visible=False,
    template="plotly_white",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    hovermode="x unified",
    yaxis_title="Harga",
    xaxis_title="Tanggal",
)
st.plotly_chart(fig_candle, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TECHNICAL INDICATORS TABS
# ═══════════════════════════════════════════════════════════════════════════════
tab_rsi, tab_macd, tab_vol, tab_bb = st.tabs(["📊 RSI", "📈 MACD", "📦 Volume", "📐 Bollinger Bands"])

with tab_rsi:
    if "RSI" in df_ta.columns:
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(
            x=df_ta.index, y=df_ta["RSI"],
            mode="lines", name="RSI (14)",
            line=dict(color="#9C27B0", width=2.5)
        ))
        fig_rsi.add_hrect(y0=70, y1=100, fillcolor="red", opacity=0.1,
                          annotation_text="Overbought", annotation_position="top right")
        fig_rsi.add_hrect(y0=0, y1=30, fillcolor="green", opacity=0.1,
                          annotation_text="Oversold", annotation_position="bottom right")
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", line_width=1)
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", line_width=1)
        fig_rsi.update_layout(
            title="Relative Strength Index (RSI 14)",
            height=300, template="plotly_white",
            yaxis_range=[0, 100], yaxis_title="RSI"
        )
        st.plotly_chart(fig_rsi, use_container_width=True)
    else:
        st.info("RSI belum tersedia. Jalankan feature engineering terlebih dahulu.")

with tab_macd:
    if all(c in df_ta.columns for c in ["MACD", "MACD_signal", "MACD_hist"]):
        fig_macd = go.Figure()
        fig_macd.add_trace(go.Scatter(
            x=df_ta.index, y=df_ta["MACD"],
            mode="lines", name="MACD", line=dict(color="#3F51B5", width=2)
        ))
        fig_macd.add_trace(go.Scatter(
            x=df_ta.index, y=df_ta["MACD_signal"],
            mode="lines", name="Signal", line=dict(color="#FF5722", width=2)
        ))
        colors = ["#4CAF50" if c >= 0 else "#F44336" for c in df_ta["MACD_hist"]]
        fig_macd.add_trace(go.Bar(
            x=df_ta.index, y=df_ta["MACD_hist"],
            name="Histogram", marker_color=colors, opacity=0.6
        ))
        fig_macd.update_layout(
            title="MACD (12, 26, 9)", height=300, template="plotly_white"
        )
        st.plotly_chart(fig_macd, use_container_width=True)
    else:
        st.info("MACD belum tersedia.")

with tab_vol:
    fig_vol = go.Figure()
    fig_vol.add_trace(go.Bar(
        x=df.index, y=df["Volume"],
        marker_color=np.where(df["Close"] >= df["Open"], "#26a69a", "#ef5350"),
        name="Volume", opacity=0.8
    ))
    if "Volume_SMA" in df_ta.columns:
        fig_vol.add_trace(go.Scatter(
            x=df_ta.index, y=df_ta["Volume_SMA"],
            mode="lines", name="Volume SMA (20)",
            line=dict(color="#FFC107", width=2.5)
        ))
    fig_vol.update_layout(title="Volume Perdagangan", height=250, template="plotly_white")
    st.plotly_chart(fig_vol, use_container_width=True)

with tab_bb:
    if all(c in df_ta.columns for c in ["BB_upper", "BB_middle", "BB_lower"]):
        fig_bb = go.Figure()
        fig_bb.add_trace(go.Scatter(
            x=df_ta.index, y=df["Close"],
            mode="lines", name="Close", line=dict(color="#1f77b4", width=2)
        ))
        fig_bb.add_trace(go.Scatter(
            x=df_ta.index, y=df_ta["BB_upper"],
            mode="lines", name="Upper Band (2σ)",
            line=dict(color="#9E9E9E", width=1.5, dash="dot")
        ))
        fig_bb.add_trace(go.Scatter(
            x=df_ta.index, y=df_ta["BB_middle"],
            mode="lines", name="Middle Band (SMA 20)",
            line=dict(color="#607D8B", width=1.5)
        ))
        fig_bb.add_trace(go.Scatter(
            x=df_ta.index, y=df_ta["BB_lower"],
            mode="lines", name="Lower Band (2σ)",
            line=dict(color="#9E9E9E", width=1.5, dash="dot"),
            fill="tonextx", fillcolor="rgba(158,158,158,0.08)"
        ))
        fig_bb.update_layout(
            title="Bollinger Bands (20, 2)", height=300, template="plotly_white"
        )
        st.plotly_chart(fig_bb, use_container_width=True)
    else:
        st.info("Bollinger Bands belum tersedia.")

st.divider()


# ═══════════════════════════════════════════════════════════════════════════════
# PREDICTION SECTION
# ═══════════════════════════════════════════════════════════════════════════════
st.subheader("🔮 Prediksi Harga")

future_days = st.slider(
    "⏩ Horizon Prediksi",
    min_value=7, max_value=90, value=30, step=7,
    help="Jumlah hari ke depan yang akan diprediksi"
)

col_pred_main, col_pred_info = st.columns([3, 1])

with col_pred_main:
    if st.button("🚀 Jalankan Prediksi", type="primary", use_container_width=True):
        with st.spinner(f"Melakukan prediksi {model_choice} untuk {future_days} hari..."):
            try:
                # Determine model
                if model_choice == "LSTM":
                    predictions = predict_lstm(df_ta, future_days)
                    model_name = "LSTM"
                elif model_choice == "Prophet":
                    predictions = predict_prophet(df, future_days)
                    model_name = "Prophet"
                else:  # Ensemble
                    lstm_pred = predict_lstm(df_ta, future_days)
                    prophet_pred = predict_prophet(df, future_days)
                    predictions = (lstm_pred + prophet_pred) / 2
                    model_name = "Ensemble (LSTM + Prophet)"

                # Load real metrics from training
                import json
                metrics_file = os.path.join(PROJECT_ROOT, "reports", "metrics.json")
                real_metrics = None
                if os.path.exists(metrics_file):
                    with open(metrics_file) as mf:
                        saved = json.load(mf)
                        real_metrics = saved.get("lstm_metrics") or saved.get("prophet_metrics")

                # Build future dates (business days only)
                future_dates = pd.date_range(
                    start=df.index[-1] + timedelta(days=1),
                    periods=future_days, freq="B"
                )

                # Plot
                fig_pred = go.Figure()

                # Historical (last 90 days)
                hist_len = min(90, len(df))
                fig_pred.add_trace(go.Scatter(
                    x=df.index[-hist_len:],
                    y=df["Close"].tail(hist_len),
                    mode="lines+markers",
                    name="Historis",
                    line=dict(color="#2196F3", width=2.5),
                    marker=dict(size=3)
                ))

                # Prediction
                fig_pred.add_trace(go.Scatter(
                    x=future_dates,
                    y=predictions,
                    mode="lines+markers",
                    name=f"Prediksi {model_name}",
                    line=dict(color="#FF5722", width=2.5, dash="dash"),
                    marker=dict(size=5, symbol="diamond")
                ))

                # Confidence band (± 2 std)
                std_est = np.std(predictions) * 0.5
                fig_pred.add_trace(go.Scatter(
                    x=list(future_dates) + list(future_dates)[::-1],
                    y=list(predictions + std_est * 2) + list(predictions - std_est * 2)[::-1],
                    fill="toself",
                    fillcolor="rgba(255, 87, 34, 0.1)",
                    line=dict(color="rgba(255,87,34,0)"),
                    name="Confidence ±2σ",
                    showlegend=True,
                ))

                fig_pred.update_layout(
                    title=f"Prediksi {ticker} — {model_name} ({future_days} hari ke depan)",
                    height=420,
                    template="plotly_white",
                    hovermode="x unified",
                    yaxis_title="Harga",
                    xaxis_title="Tanggal",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_pred, use_container_width=True)

                # Metrics summary
                st.subheader("📊 Ringkasan Metrik (Test Set Real)")
                m1, m2, m3, m4 = st.columns(4)
                if real_metrics:
                    with m1:
                        st.metric("MAE", f"IDR {real_metrics['MAE']:.4f}",
                                  help="Mean Absolute Error — rata-rata error absolut")
                    with m2:
                        st.metric("RMSE", f"IDR {real_metrics['RMSE']:.4f}",
                                  help="Root Mean Square Error — penalti error besar")
                    with m3:
                        st.metric("MAPE", f"{real_metrics['MAPE']:.4f}%",
                                  help="Mean Absolute Percentage Error — error dalam %")
                    with m4:
                        st.metric("R²", f"{real_metrics['R2']:.4f}",
                                  help="R-squared — proporsi varians yang dijelaskan")
                    st.caption("✅ Metrik dihitung pada data test (20% data terakhir)")
                else:
                    # Placeholder when no trained model exists yet
                    with m1:
                        st.metric("MAE", "— (belum dilatih)",
                                  help="Jalankan: python train.py --ticker BBCA.JK --model lstm")
                    with m2:
                        st.metric("RMSE", "— (belum dilatih)",
                                  help="Jalankan: python train.py --ticker BBCA.JK --model lstm")
                    with m3:
                        st.metric("MAPE", "— (belum dilatih)",
                                  help="Jalankan: python train.py --ticker BBCA.JK --model lstm")
                    with m4:
                        st.metric("R²", "— (belum dilatih)",
                                  help="Jalankan: python train.py --ticker BBCA.JK --model lstm")
                    st.warning("⚠️ Model belum dilatih. Jalankan: `python train.py --ticker BBCA.JK --model lstm`")

                # Prediction table
                pred_df = pd.DataFrame({
                    "Tanggal": future_dates,
                    "Prediksi": predictions,
                }).set_index("Tanggal")
                pred_df.index = pred_df.index.strftime("%Y-%m-%d")
                with st.expander("📋 Tabel Prediksi Harian"):
                    st.dataframe(pred_df.style.format("{:.2f}"), use_container_width=True)

            except FileNotFoundError as e:
                st.error(
                    f"❌ Model belum ditemukan.\n\n"
                    f"Jalankan perintah berikut terlebih dahulu:\n\n"
                    f"```bash\npython train.py --ticker {ticker} --period {period} --model all\n```"
                )
            except Exception as e:
                st.error(f"❌ Error saat prediksi: {e}")

with col_pred_info:
    st.markdown("### 📌 Model Info")
    st.markdown("""
    | Parameter | LSTM | Prophet |
    |---|---|---|
    | Lookback | 60 hari | — |
    | LSTM Units | 50→50→25 | — |
    | Dropout | 0.2 | — |
    | Seasonality | — | Yearly+Weekly |
    | Changepoint | — | 0.05 |
    | Optimizer | Adam | L-BFGS |
    """)
    st.markdown("---")
    st.markdown("### 📊 Metrik")
    st.markdown("""
    - **MAE** — Mean Absolute Error
    - **RMSE** — Root Mean Square Error
    - **MAPE** — Mean Abs. Percentage Error
    - **Backtest** — Sliding 30-day window
    """)
    st.markdown("---")
    st.markdown("### ⚠️ Disclaimer")
    st.caption(
        "Proyek ini bersifat **edukasional**. "
        "Prediksi **BUKAN** nasihat finansial. "
        "Jangan investasikan berdasarkan "
        "prediksi ini tanpa riset mandiri."
    )

st.divider()


# ═══════════════════════════════════════════════════════════════════════════════
# HISTORICAL PRICE STATS
# ═══════════════════════════════════════════════════════════════════════════════
with st.expander("📈 Statistik Harga Historis"):
    stats_col1, stats_col2, stats_col3 = st.columns(3)

    returns = df["Close"].pct_change().dropna()
    rolling_30 = df["Close"].rolling(30).mean()
    rolling_std = df["Close"].rolling(30).std()

    with stats_col1:
        st.markdown("**📊 Return Statistik**")
        st.write(f"- Daily Return Rata-rata: `{returns.mean()*100:.3f}%`")
        st.write(f"- Daily Return Std Dev:  `{returns.std()*100:.3f}%`")
        st.write(f"- Daily Return Min:      `{returns.min()*100:.3f}%`")
        st.write(f"- Daily Return Max:      `{returns.max()*100:.3f}%`")

    with stats_col2:
        st.markdown("**📉 Volatilitas (30 hari)**")
        st.write(f"- Mean:  `{rolling_std.mean():.2f}`")
        st.write(f"- Max:   `{rolling_std.max():.2f}`")
        st.write(f"- Min:   `{rolling_std.min():.2f}`")

    with stats_col3:
        st.markdown("**📊 Distribusi Harga**")
        st.write(f"- Mean:  `{df['Close'].mean():.2f}`")
        st.write(f"- Median:`{df['Close'].median():.2f}`")
        st.write(f"- Skew:  `{df['Close'].skew():.3f}`")
        st.write(f"- Kurtosis:`{df['Close'].kurtosis():.3f}`")


# ═══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════════
st.divider()
col_f1, col_f2 = st.columns(2)
with col_f1:
    st.markdown(
        "<p style='text-align:left; color:gray; font-size:0.85rem;'>"
        "📈 Stock Price Forecasting · Dibuat oleh <b>Fadil Iyad Rofid</b> · 2026 · "
        "TensorFlow · Prophet · Streamlit · yfinance"
        "</p>",
        unsafe_allow_html=True
    )
with col_f2:
    st.markdown(
        "<p style='text-align:right; color:gray; font-size:0.8rem;'>"
        "🇮🇩 Data Saham Indonesia: BBCA.JK · BBRI.JK · TLKM.JK · UNVR.JK · HMSN.JK<br>"
        "📊 Sumber: Yahoo Finance (IDX)"
        "</p>",
        unsafe_allow_html=True
    )
