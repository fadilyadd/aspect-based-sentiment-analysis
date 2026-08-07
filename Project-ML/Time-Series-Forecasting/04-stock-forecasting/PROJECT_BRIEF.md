# PROJECT BRIEF — Prediksi Harga Saham dengan Deep Learning

## 📋 Ringkasan Proyek

| **Item** | **Detail** |
|---|---|
| **Nama Proyek** | Stock Price Forecasting |
| **Pemilik** | Fadil Iyad Rofid |
| **Lokasi** | `D:\Project-ML-Iyd\04-stock-forecasting\` |
| **Bahasa Dokumentasi** | Bahasa Indonesia |
| **Kualitas** | Profesional Portfolio |

---

## 1. Gambaran Proyek

**Prediksi Harga Saham dengan Deep Learning** adalah aplikasi berbasis machine learning yang dirancang untuk memprediksi harga penutupan saham masa depan menggunakan data historis. Proyek ini menggunakan pendekatan hybrid: **LSTM (Long Short-Term Memory)** untuk pemodelan sekuensial dan **Facebook Prophet** untuk dekomposisi tren/stasioneritas, yang keduanya disajikan melalui **dashboard interaktif Streamlit**.

Target default: `BBCA.JK` (Bank Central Asia — saham.IDX) dengan fallback `AAPL` (Apple Inc. — NYSE).

---

## 2. Pernyataan Masalah & Solusi

### Masalah
- Keputusan investasi saham sering dilakukan secara impulsif tanpa dasar data kuantitatif
- Fluktuasi harga pasar yang kompleks membuat prediksi manual menjadi sangat sulit
- Kebutuhan akan alat bantu analisis yang dapat diakses secara real-time

### Solusi
- Mengumpulkan data historis otomatis via **yfinance**
- Melatih model **LSTM** dengan window 60 hari untuk menangkap dependensi jangka panjang
- Menjalankan **Prophet** secara paralel sebagai baseline perbandingan
- Menyajikan hasil prediksi + visualisasi interaktif via **Streamlit**
- Mengukur performa model secara kuantitatif menggunakan **MAE, RMSE, MAPE**

---

## 3. Tech Stack

```
┌─────────────────────────────────────────────────────────────┐
│                      FRONTEND / UI                          │
│                   Streamlit Dashboard                       │
│         Candlestick chart · Line chart · Metrics           │
├─────────────────────────────────────────────────────────────┤
│                      BACKEND / ML                           │
│   LSTM (TensorFlow/Keras)  │  Prophet (Meta)                │
│   Feature Engineering      │  Model Evaluation               │
├─────────────────────────────────────────────────────────────┤
│                    DATA / INFRASTRUCTURE                    │
│      yfinance  │  pandas  │  numpy  │  matplotlib           │
│      scikit-learn  │  plotly  │  joblib  │  GitHub Actions   │
└─────────────────────────────────────────────────────────────┘
```

### Detail Library
| Library | Versi Min | Fungsi |
|---|---|---|
| `tensorflow` | 2.15 | LSTM neural network |
| `prophet` | 1.1 | Time series decomposition |
| `yfinance` | 0.2 | Fetch historical stock data |
| `streamlit` | 1.30 | Interactive dashboard |
| `pandas` | 2.0 | Data manipulation |
| `numpy` | 1.24 | Numerical computation |
| `matplotlib` | 3.7 | Static visualization |
| `plotly` | 5.18 | Interactive charts |
| `scikit-learn` | 1.4 | Evaluation metrics |
| `joblib` | 1.3 | Model serialization |

---

## 4. Fitur Utama

### 🔹 Fitur Inti
1. **Input ticker dinamis** — pilih saham apa pun (Yahoo Finance ticker)
2. **Pengambilan data historis** — otomatis via yfinance (default: 5 tahun)
3. **Feature Engineering** — RSI, MACD, SMA (20, 50), EMA, Bollinger Bands, Volume
4. **Pelatihan LSTM** — lookback 60 hari, normalisasi MinMax, dropout 0.2
5. **Pelatihan Prophet** — dekomposisi tren + musiman
6. **Perbandingan model** — plot LSTM vs Prophet vs aktual
7. **Evaluasi kuantitatif** — MAE, RMSE, MAPE, backtesting

### 🔹 Fitur Dashboard
8. **Candlestick chart** — plotly interactive OHLCV
9. **Prediksi masa depan** — 30/60/90 hari ke depan
10. **Confidence interval** — visualisasi uncertainty
11. **Download model** — export .h5 / .pkl
12. **Export laporan** — CSV evaluasi metrik

---

## 5. Struktur Proyek

```
04-stock-forecasting/
│
├── PROJECT_BRIEF.md              ← Dokumen brief ini
├── README.md                     ← Panduan proyek (badges, install, usage)
├── requirements.txt              ← Semua dependensi Python
├── .gitignore                    ← Exclude data, cache, model weights
│
├── app.py                         ← Streamlit dashboard (entry point)
├── train.py                       ← Script pelatihan model
│
├── src/
│   ├── __init__.py
│   ├── data_fetcher.py            ← yfinance data collection
│   ├── feature_engineering.py     ← RSI, MACD, SMA, BB
│   ├── lstm_model.py              ← LSTM architecture & training
│   ├── prophet_model.py           ← Prophet setup & training
│   ├── evaluation.py              ← MAE, RMSE, MAPE, backtest
│   └── visualization.py           ← Candlestick, line, metrics plot
│
├── models/
│   ├── lstm_model.h5              ← Trained LSTM weights
│   ├── prophet_model.pkl          ← Trained Prophet object
│   └── scaler.pkl                 ← Fitted MinMaxScaler
│
├── data/
│   ├── raw/                       ← Raw yfinance CSV downloads
│   └── processed/                 ← Cleaned, feature-enriched CSVs
│
├── notebooks/
│   ├── 01_eda.ipynb               ← Exploratory Data Analysis
│   ├── 02_lstm_training.ipynb     ← LSTM experimentation
│   └── 03_prophet_training.ipynb  ← Prophet experimentation
│
├── reports/
│   ├── figures/                    ← Saved plots (PNG)
│   └── metrics.json               ← Evaluation results
│
└── tests/
    ├── test_data_fetcher.py
    ├── test_feature_engineering.py
    ├── test_lstm_model.py
    └── test_evaluation.py
```

---

## 6. Rencana Implementasi 8 Tahap

### Tahap 1 — Pengumpulan Data *(Week 1)*
```
✓ Install dependencies
✓ Buat struktur folder
✓ Implementasi data_fetcher.py (yfinance wrapper)
✓ Fetch BBCA.JK / AAPL — 5 tahun data historis
✓ Simpan ke data/raw/
✓ Unit test
```

### Tahap 2 — Preprocessing & Feature Engineering *(Week 1–2)*
```
✓ Eksplorasi data (EDA notebook)
✓ Handling missing values
✓ Hitung RSI (14-day relative strength)
✓ Hitung MACD (12/26/9 EMA)
✓ Hitung SMA 20 & SMA 50
✓ Hitung Bollinger Bands (20-day, 2σ)
✓ Hitung Volume + Volume SMA
✓ Split data: 80% train / 20% test (time-series aware)
✓ Normalisasi MinMaxScaler
```

### Tahap 3 — Arsitektur & Pelatihan LSTM *(Week 2–3)*
```
✓ Definisikan arsitektur LSTM:
    - Input: (60, 1) — 60-day lookback window
    - Layer 1: LSTM(50, return_sequences=True) + Dropout(0.2)
    - Layer 2: LSTM(50) + Dropout(0.2)
    - Layer 3: Dense(25, activation='relu')
    - Output: Dense(1)
✓ Compile: Adam(learning_rate=0.001) + MSE loss
✓ Training: epochs=50, batch_size=32, validation_split=0.1
✓ Simpan model: models/lstm_model.h5
✓ Simpan scaler: models/scaler.pkl
```

### Tahap 4 — Pelatihan Prophet *(Week 2–3)*
```
✓ Siapkan DataFrame format Prophet (ds, y)
✓ Inisialisasi Prophet:
    - yearly_seasonality=True
    - weekly_seasonality=True
    - daily_seasonality=False
    - changepoint_prior_scale=0.05
✓ Training: model.fit(df_train)
✓ Generate future dataframe (90 hari)
✓ Simpan: models/prophet_model.pkl
```

### Tahap 5 — Evaluasi Model *(Week 3)*
```
✓ Hitung MAE (Mean Absolute Error)
✓ Hitung RMSE (Root Mean Square Error)
✓ Hitung MAPE (Mean Absolute Percentage Error)
✓ Backtesting: sliding window 30 hari
✓ Bandingkan LSTM vs Prophet vs naive (last-day) baseline
✓ Simpan metrics ke reports/metrics.json
✓ Generate comparison plots
```

### Tahap 6 — Dashboard Streamlit *(Week 3–4)*
```
✓ Layout: sidebar ticker input + main area charts
✓ Tampilkan candlestick chart (plotly)
✓ Tampilkan historical price + prediction overlay
✓ Tampilkan metrik evaluasi (st.metric cards)
✓ Tampilkan feature importance / technical indicators
✓ Multi-model toggle: LSTM / Prophet / Ensemble
✓ Range selector: 1M, 3M, 6M, 1Y, 5Y
✓ Future prediction: 30/60/90 day slider
```

### Tahap 7 — Prediction API *(Week 4)*
```
✓ Endpoint GET /predict?ticker=BBAC.JK&days=30
✓ Endpoint GET /metrics?ticker=BBAC.JK
✓ FastAPI wrapper (optional, jika ingin REST API)
✓ Input validation & error handling
✓ Return: JSON { predicted_price, confidence_interval, metrics }
```

### Tahap 8 — Deployment *(Week 4–5)*
```
✓ README.md lengkap dengan demo GIF
✓ GitHub Actions CI/CD:
    - lint (flake8)
    - test (pytest)
    - streamlit app smoke test
✓ Opsional: Deploy Streamlit Cloud / Render / Railway
✓ Dokumentasi API endpoints
✓ Slide presentasi hasil (bisa gunakan Skill morph-ppt)
```

---

## 7. Template README.md

```markdown
# 📈 Stock Price Forecasting — Deep Learning

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)](https://tensorflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Build](https://img.shields.io/badge/Build-Passing-brightgreen.svg)]()

> Prediksi harga saham masa depan menggunakan LSTM & Prophet dengan dashboard interaktif Streamlit.

## 🎯 Demo

*[Tambahkan GIF demo aplikasi di sini]*

## ✨ Fitur

- 📊 **Dashboard Interaktif** — Visualisasi candlestick, moving average, dan prediksi
- 🤖 **Dual Model** — LSTM untuk sekuens jangka panjang + Prophet untuk tren & musiman
- 📉 **Teknis Indikator** — RSI, MACD, SMA, Bollinger Bands, Volume
- 📈 **Evaluasi Kuantitatif** — MAE, RMSE, MAPE, backtesting
- ⏩ **Prediksi Masa Depan** — 30/60/90 hari ke depan
- 🔄 **Multi-Ticker** — Semua saham yang didukung Yahoo Finance

## 🛠️ Tech Stack

<p align="center">
  <img src="https://img.shields.io/badge/TensorFlow-2.15+-orange?style=for-the-badge" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Prophet-1.1+-blue?style=for-the-badge" alt="Prophet"/>
  <img src="https://img.shields.io/badge/yFinance-0.2+-yellow?style=for-the-badge" alt="yFinance"/>
  <img src="https://img.shields.io/badge/Streamlit-1.30+-red?style=for-the-badge" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/pandas-2.0+-green?style=for-the-badge" alt="pandas"/>
  <img src="https://img.shields.io/badge/Plotly-5.18+-purple?style=for-the-badge" alt="Plotly"/>
</p>

## 📦 Instalasi

```bash
# Clone repository
git clone https://github.com/fadil-iyad/stock-forecasting.git
cd stock-forecasting

# Buat virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

## 🚀 Usage

### Training Model
```bash
python train.py --ticker BBCA.JK --period 5y --model lstm
python train.py --ticker BBCA.JK --period 5y --model prophet
```

### Jalankan Dashboard
```bash
streamlit run app.py --server.port 8501
```

### API (Opsional)
```bash
uvicorn api:app --reload --port 8000
```

## 📂 Struktur Proyek

```
04-stock-forecasting/
├── app.py                  # Streamlit dashboard
├── train.py               # Training script
├── src/                   # Source modules
├── models/                # Saved model weights
├── data/                  # Raw & processed data
├── notebooks/             # Jupyter EDA & experiments
├── reports/               # Evaluation metrics & figures
└── tests/                 # Unit tests
```

## 📊 Hasil Evaluasi

| Model | MAE | RMSE | MAPE |
|-------|-----|------|------|
| Naive (Last-Day) | — | — | — |
| Prophet | — | — | — |
| LSTM | — | — | — |
| Ensemble | — | — | — |

*[Lengkapi tabel dengan hasil aktual dari training]*

## 🙏 Acknowledgments

- Data disediakan oleh [Yahoo Finance](https://finance.yahoo.com/) via `yfinance`
- Model Prophet oleh [Meta AI](https://facebook.github.io/prophet/)
- Inspirasi arsitektur LSTM dari [Shaikh et al., 2023]

---

Dibuat oleh **Fadil Iyad Rofid** · 2026
```

---

## 8. requirements.txt

```
# Deep Learning
tensorflow>=2.15.0

# Time Series
prophet>=1.1.0

# Data
yfinance>=0.2.0
pandas>=2.0.0
numpy>=1.24.0

# Visualization
matplotlib>=3.7.0
plotly>=5.18.0
seaborn>=0.12.0

# ML / Evaluation
scikit-learn>=1.4.0
joblib>=1.3.0

# Dashboard
streamlit>=1.30.0
streamlit-option-menu>=0.3.0

# API (optional)
fastapi>=0.110.0
uvicorn>=0.27.0

# Utilities
python-dotenv>=1.0.0
tqdm>=4.66.0

# Testing
pytest>=8.0.0
pytest-cov>=4.1.0
```

---

## 9. .gitignore

```
# Byte-compiled / dynamic objects
__pycache__/
*.py[cod]
*$py.class

# Distribution / packaging
dist/
build/
*.egg-info/

# Virtual environment
venv/
env/
.venv/
ENV/

# Jupyter Notebook
.ipynb_checkpoints/
*.ipynb_checkpoints

# Data (large files — keep structure, not content)
data/raw/
data/processed/
models/*.h5
models/*.pkl
models/*.pkl.zstd
reports/*.json
reports/figures/*.png

# Logs
*.log
logs/

# OS
.DS_Store
Thumbs.db
desktop.ini

# IDE
.vscode/
.idea/
*.swp
*.swo

# Secrets
.env
.env.local
*.pem
*.key

# CI/CD
.github/
```

---

## 10. Skeleton: train.py

```python
"""
train.py — Script pelatihan model prediksi harga saham
======================================================
Penggunaan:
    python train.py --ticker BBCA.JK --period 5y --model lstm
    python train.py --ticker BBCA.JK --period 5y --model prophet
    python train.py --ticker AAPL --period 5y --model all
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── Project paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from data_fetcher import fetch_stock_data
from feature_engineering import add_technical_indicators
from lstm_model import build_lstm, train_lstm, save_lstm_model
from prophet_model import build_prophet, train_prophet, save_prophet_model
from evaluation import evaluate_model


# ── Hyperparameters ─────────────────────────────────────────────────────────
LSTM_PARAMS = {
    "lookback": 60,          # 60-day lookback window
    "lstm_units_1": 50,
    "lstm_units_2": 50,
    "dense_units": 25,
    "dropout_rate": 0.2,
    "learning_rate": 0.001,
    "epochs": 50,
    "batch_size": 32,
    "validation_split": 0.1,
}

PROPHET_PARAMS = {
    "yearly_seasonality": True,
    "weekly_seasonality": True,
    "daily_seasonality": False,
    "changepoint_prior_scale": 0.05,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train LSTM or Prophet stock price prediction model"
    )
    parser.add_argument("--ticker", type=str, default="BBCA.JK",
                        help="Yahoo Finance ticker symbol (e.g. BBCA.JK, AAPL)")
    parser.add_argument("--period", type=str, default="5y",
                        help="Data period: 1d,5d,1mo,3mo,6mo,1y,2y,5y,10y,ytd,max")
    parser.add_argument("--model", type=str, default="all",
                        choices=["lstm", "prophet", "all"],
                        help="Model to train: lstm, prophet, or all")
    parser.add_argument("--output_dir", type=str, default="models",
                        help="Directory to save trained models")
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"\n{'='*60}")
    print(f"  STOCK PRICE FORECASTING — TRAINING PIPELINE")
    print(f"{'='*60}")
    print(f"  Ticker  : {args.ticker}")
    print(f"  Period  : {args.period}")
    print(f"  Model   : {args.model.upper()}")
    print(f"{'='*60}\n")

    # 1. Fetch data
    print("[1/5] Mengambil data historis dari Yahoo Finance...")
    df = fetch_stock_data(ticker=args.ticker, period=args.period)
    print(f"      ✓ Data diterima: {len(df)} baris")
    print(f"      ✓ Rentang: {df.index[0].date()} → {df.index[-1].date()}")

    # 2. Feature engineering
    print("\n[2/5] Feature engineering (RSI, MACD, SMA, Bollinger Bands)...")
    df = add_technical_indicators(df)
    print(f"      ✓ {df.shape[1]} total kolom")

    # 3. Train LSTM
    lstm_metrics = None
    if args.model in ["lstm", "all"]:
        print("\n[3/5] Melatih model LSTM...")
        print(f"      Lookback: {LSTM_PARAMS['lookback']} hari")
        print(f"      Epochs: {LSTM_PARAMS['epochs']}, Batch: {LSTM_PARAMS['batch_size']}")
        lstm_metrics = train_lstm(df, LSTM_PARAMS, output_dir=args.output_dir)
        print(f"      ✓ MAE: {lstm_metrics['MAE']:.4f}")
        print(f"      ✓ RMSE: {lstm_metrics['RMSE']:.4f}")
        print(f"      ✓ MAPE: {lstm_metrics['MAPE']:.2f}%")

    # 4. Train Prophet
    prophet_metrics = None
    if args.model in ["prophet", "all"]:
        print("\n[4/5] Melatih model Prophet...")
        prophet_metrics = train_prophet(df, PROPHET_PARAMS, output_dir=args.output_dir)
        print(f"      ✓ MAE: {prophet_metrics['MAE']:.4f}")
        print(f"      ✓ RMSE: {prophet_metrics['RMSE']:.4f}")
        print(f"      ✓ MAPE: {prophet_metrics['MAPE']:.2f}%")

    # 5. Save results
    print("\n[5/5] Menyimpan hasil evaluasi...")
    results = {
        "ticker": args.ticker,
        "period": args.period,
        "lstm_params": LSTM_PARAMS,
        "prophet_params": PROPHET_PARAMS,
        "lstm_metrics": lstm_metrics,
        "prophet_metrics": prophet_metrics,
    }
    os.makedirs("reports", exist_ok=True)
    with open("reports/metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("      ✓ Hasil disimpan ke reports/metrics.json")

    print(f"\n{'='*60}")
    print("  ✅ PELATIHAN SELESAI")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
```

---

## 11. Skeleton: app.py (Streamlit Dashboard)

```python
"""
app.py — Streamlit Dashboard: Stock Price Forecasting
======================================================
Jalankan: streamlit run app.py --server.port 8501
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import yfinance as yf

# ── Project setup ────────────────────────────────────────────────────────────
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_fetcher import fetch_stock_data
from feature_engineering import add_technical_indicators
from lstm_model import load_lstm_model, predict_lstm
from prophet_model import load_prophet_model, predict_prophet
from evaluation import evaluate_model


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="📈 Stock Price Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {font-size:2rem; font-weight:700; color:#1f77b4;}
    .metric-card {background:#f0f2f6; padding:1rem; border-radius:0.5rem; text-align:center;}
    .stMetric {background:#f0f2f6; padding:0.75rem; border-radius:0.5rem;}
    div[data-testid="stMetricValue"] {font-size:1.5rem; font-weight:bold;}
</style>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Pengaturan")
    st.divider()

    ticker = st.text_input(
        "📌 Ticker Saham",
        value="BBCA.JK",
        help="Kode ticker Yahoo Finance (contoh: BBCA.JK, AAPL, MSFT)"
    ).upper().strip()

    available_tickers = ["BBCA.JK", "AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]
    if ticker not in available_tickers:
        st.warning(f"Ticker '{ticker}' belum di preset. Pastikan valid di Yahoo Finance.")

    period = st.selectbox(
        "📅 Rentang Data",
        options=["1mo", "3mo", "6mo", "1y", "2y", "5y"],
        index=4,
        help="Rentang data historis yang akan diambil"
    )

    model_choice = st.radio(
        "🤖 Pilih Model",
        options=["LSTM", "Prophet", "Ensemble"],
        horizontal=True,
    )

    st.divider()
    st.caption(f"Dibuat oleh **Fadil Iyad Rofid** · 2026")


# ── Title ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">📈 Prediksi Harga Saham</p>', unsafe_allow_html=True)
st.markdown(f"Menggunakan **LSTM** dan **Prophet** · Data: **{ticker}** · Periode: **{period}**")
st.divider()


# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_data(ticker: str, period: str) -> pd.DataFrame:
    df = fetch_stock_data(ticker=ticker, period=period)
    return df

try:
    df = load_data(ticker, period)
    df_ta = add_technical_indicators(df.copy())
    st.success(f"✅ Data {ticker} berhasil dimuat — {len(df)} baris")
except Exception as e:
    st.error(f"❌ Gagal memuat data: {e}")
    st.stop()


# ── Key metrics row ───────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
latest_price = df["Close"].iloc[-1]
prev_price = df["Close"].iloc[-2]
change = latest_price - prev_price
change_pct = (change / prev_price) * 100
high_52w = df["High"].tail(252).max()
low_52w = df["Low"].tail(252).min()
volume_avg = df["Volume"].tail(20).mean()

with col1:
    st.metric("Harga Terakhir", f"Rp {latest_price:,.2f}" if ".JK" in ticker else f"$ {latest_price:.2f}",
              delta=f"{change:+.2f} ({change_pct:+.2f}%)")
with col2:
    st.metric("52W High", f"{high_52w:,.2f}")
with col3:
    st.metric("52W Low", f"{low_52w:,.2f}")
with col4:
    st.metric("Rata-rata Volume (20d)", f"{volume_avg:,.0f}")

st.divider()


# ── Candlestick Chart ─────────────────────────────────────────────────────────
st.subheader("🕯️ Candlestick Chart")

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
))

# SMA overlays
if "SMA_20" in df_ta.columns:
    fig_candle.add_trace(go.Scatter(
        x=df_ta.index, y=df_ta["SMA_20"],
        mode="lines", name="SMA 20",
        line=dict(color="#2196F3", width=1.5)
    ))
if "SMA_50" in df_ta.columns:
    fig_candle.add_trace(go.Scatter(
        x=df_ta.index, y=df_ta["SMA_50"],
        mode="lines", name="SMA 50",
        line=dict(color="#FF9800", width=1.5)
    ))

fig_candle.update_layout(
    height=500,
    xaxis_rangeslider_visible=False,
    template="plotly_white",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    hovermode="x unified",
)
st.plotly_chart(fig_candle, use_container_width=True)


# ── Technical Indicators ─────────────────────────────────────────────────────
tab_rsi, tab_macd, tab_vol = st.tabs(["📊 RSI", "📈 MACD", "📦 Volume"])

with tab_rsi:
    if "RSI" in df_ta.columns:
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(
            x=df_ta.index, y=df_ta["RSI"],
            mode="lines", name="RSI (14)",
            line=dict(color="#9C27B0", width=2)
        ))
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought (70)")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold (30)")
        fig_rsi.update_layout(title="Relative Strength Index (RSI 14)", height=300, template="plotly_white")
        st.plotly_chart(fig_rsi, use_container_width=True)
    else:
        st.info("RSI belum tersedia di dataset.")

with tab_macd:
    if "MACD" in df_ta.columns:
        fig_macd = go.Figure()
        fig_macd.add_trace(go.Scatter(x=df_ta.index, y=df_ta["MACD"],
                                       mode="lines", name="MACD", line=dict(color="#3F51B5")))
        fig_macd.add_trace(go.Scatter(x=df_ta.index, y=df_ta["MACD_signal"],
                                       mode="lines", name="Signal", line=dict(color="#FF5722")))
        colors = ["#4CAF50" if c >= 0 else "#F44336" for c in df_ta["MACD_hist"]]
        fig_macd.add_trace(go.Bar(x=df_ta.index, y=df_ta["MACD_hist"],
                                   name="Histogram", marker_color=colors, opacity=0.5))
        fig_macd.update_layout(title="MACD (12, 26, 9)", height=300, template="plotly_white")
        st.plotly_chart(fig_macd, use_container_width=True)
    else:
        st.info("MACD belum tersedia di dataset.")

with tab_vol:
    fig_vol = go.Figure()
    fig_vol.add_trace(go.Bar(
        x=df.index, y=df["Volume"],
        marker_color=np.where(df["Close"] >= df["Open"], "#26a69a", "#ef5350"),
        name="Volume"
    ))
    if "Volume_SMA" in df_ta.columns:
        fig_vol.add_trace(go.Scatter(
            x=df_ta.index, y=df_ta["Volume_SMA"],
            mode="lines", name="Volume SMA (20)",
            line=dict(color="#FFC107", width=2)
        ))
    fig_vol.update_layout(title="Volume Perdagangan", height=250, template="plotly_white")
    st.plotly_chart(fig_vol, use_container_width=True)

st.divider()


# ── Prediction Section ────────────────────────────────────────────────────────
st.subheader("🔮 Prediksi Harga")

future_days = st.slider(
    "Horizon prediksi (hari)",
    min_value=7, max_value=90, value=30, step=7
)

col_pred_left, col_pred_right = st.columns([2, 1])

with col_pred_left:
    # Placeholder: replace with actual model predictions
    st.info(
        f"🔮 Model **{model_choice}** — Prediksi {future_days} hari ke depan untuk **{ticker}**\n\n"
        "Jalankan `python train.py --ticker BBCA.JK --period 5y --model all` "
        "terlebih dahulu untuk melatih model, lalu klik **Jalankan Prediksi**."
    )

    if st.button("🚀 Jalankan Prediksi", type="primary", use_container_width=True):
        with st.spinner("Melakukan prediksi..."):
            try:
                if model_choice == "LSTM":
                    predictions = predict_lstm(df_ta, future_days)
                    model_name = "LSTM"
                elif model_choice == "Prophet":
                    predictions = predict_prophet(df, future_days)
                    model_name = "Prophet"
                else:
                    lstm_pred = predict_lstm(df_ta, future_days)
                    prophet_pred = predict_prophet(df, future_days)
                    predictions = (lstm_pred + prophet_pred) / 2
                    model_name = "Ensemble"

                # Plot prediction
                fig_pred = go.Figure()
                fig_pred.add_trace(go.Scatter(
                    x=df.index[-60:], y=df["Close"].tail(60),
                    mode="lines+markers", name="Historis",
                    line=dict(color="#2196F3", width=2)
                ))
                future_dates = pd.date_range(
                    start=df.index[-1] + timedelta(days=1),
                    periods=future_days, freq="B"
                )
                fig_pred.add_trace(go.Scatter(
                    x=future_dates, y=predictions,
                    mode="lines+markers", name=f"Prediksi {model_name}",
                    line=dict(color="#FF5722", width=2, dash="dash")
                ))
                fig_pred.update_layout(
                    title=f"Prediksi {ticker} — {model_name} ({future_days} hari)",
                    height=400, template="plotly_white",
                    hovermode="x unified"
                )
                st.plotly_chart(fig_pred, use_container_width=True)

                # Prediction metrics
                st.subheader("📊 Metrik Evaluasi")
                m_col1, m_col2, m_col3 = st.columns(3)
                with m_col1:
                    st.metric("MAE", "~ nilai")   # Replace with actual evaluate_model()
                with m_col2:
                    st.metric("RMSE", "~ nilai")
                with m_col3:
                    st.metric("MAPE", "~ nilai%")

            except FileNotFoundError:
                st.error("❌ Model belum ditemukan. Jalankan `train.py` terlebih dahulu.")
            except Exception as e:
                st.error(f"❌ Error: {e}")

with col_pred_right:
    st.markdown("### 📌 Model Info")
    st.markdown("""
    | Parameter | Nilai |
    |---|---|
    | Lookback | 60 hari |
    | LSTM Units | 50, 50 |
    | Dropout | 0.2 |
    | Optimizer | Adam |
    | Loss | MSE |
    | Epochs | 50 |
    | Batch Size | 32 |
    """)
    st.markdown("---")
    st.markdown("### 📌 Metrik Evaluasi")
    st.markdown("""
    - **MAE** — Mean Absolute Error
    - **RMSE** — Root Mean Square Error
    - **MAPE** — Mean Absolute Percentage Error
    - **Backtesting** — Sliding window 30 hari
    """)

st.divider()


# ── About ─────────────────────────────────────────────────────────────────────
with st.expander("ℹ️ Tentang Proyek"):
    st.markdown("""
    **Prediksi Harga Saham dengan Deep Learning** dikembangkan oleh **Fadil Iyad Rofid**.

    ### Teknologi:
    - **LSTM** (Long Short-Term Memory) untuk menangkap pola sekuens jangka panjang
    - **Prophet** (Meta) untuk dekomposisi tren dan musiman
    - **yfinance** untuk pengambilan data historis
    - **Streamlit** untuk dashboard interaktif
    - **Plotly** untuk visualisasi candlestick dan chart

    ### Disclaimer:
    ⚠️ Proyek ini bersifat **edukasional**. Prediksi ini **BUKAN** nasihat finansial.
    Jangan gunakan untuk keputusan investasi tanpa konsultasi profesional.
    """)
```

---

## 12. Metrik Evaluasi

### Formula

| Metrik | Formula | Deskripsi |
|---|---|---|
| **MAE** | $\frac{1}{n}\sum_{t=1}^{n}\|\hat{y}_t - y_t\|$ | Rata-rata error absolut — robust terhadap outlier |
| **RMSE** | $\sqrt{\frac{1}{n}\sum_{t=1}^{n}(\hat{y}_t - y_t)^2}$ | Penalti besar pada error besar — sensitif terhadap outlier |
| **MAPE** | $\frac{100}{n}\sum_{t=1}^{n}\left\|\frac{\hat{y}_t - y_t}{y_t}\right\|$ | Error dalam persentase — intuitif untuk domain finansial |

### Backtesting Strategy

```
Train: [====================80%====================]
Test:                                    [====20%====]
Backtest: [sliding 30-day window]
  ├── Fold 1: train[-90:-30] → predict[-30:]
  ├── Fold 2: train[-120:-60] → predict[-60:-30]
  └── Fold 3: train[-150:-90] → predict[-90:-60]
```

### Target Benchmark

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| **Naive (Last-Day)** | baseline | baseline | baseline |
| **Prophet** | < 5% dari harga | < 7% dari harga | < 4% |
| **LSTM** | < 4% dari harga | < 6% dari harga | < 3% |
| **Ensemble** | < 3.5% dari harga | < 5% dari harga | < 2.5% |

---

## 13. Langkah Selanjutnya (Next Steps)

1. **Hyperparameter Tuning** — Optuna / GridSearch untuk LSTM (learning rate, lookback, layer size)
2. **Transformer-Based Model** — Implementasi Temporal Fusion Transformer (TFT) sebagai upgrade
3. **Ensemble Learning** — Bobot LSTM × Prophet × XGBoost berdasarkan validasi
4. **Real-Time Data** — WebSocket / polling yfinance untuk data real-time streaming
5. **Sentiment Analysis** — Integrasi news API (NewsAPI) sebagai fitur input
6. **Portfolio Optimization** — Recommend portfolio berdasarkan prediksi multi-ticker
7. **Mobile App** — Convert Streamlit → Flutter/React Native
8. **CI/CD** — GitHub Actions dengan automated training schedule (cron)
9. **Model Registry** — W&B / MLflow untuk versioning eksperimen
10. **Export Laporan PDF** — Otomatis generate laporan evaluasi bulanan

---

* Dokumen ini dibuat sebagai brief proyek untuk portfolio Machine Learning Fadil Iyad Rofid · 2026*
