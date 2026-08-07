# 📈 Stock Price Forecasting — Deep Learning

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)](https://tensorflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)](https://streamlit.io)
[![Prophet](https://img.shields.io/badge/Prophet-1.1-blue.svg)](https://facebook.github.io/prophet/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Build](https://img.shields.io/badge/Build-Passing-brightgreen.svg)]()

> Prediksi harga saham masa depan menggunakan LSTM & Prophet dengan dashboard interaktif Streamlit.

---

## 🎯 Demo

*[Tambahkan GIF demo aplikasi di sini]*

**Ticker Default:** `BBCA.JK` (Bank Central Asia — IDX) · Fallback: `AAPL` (Apple Inc.)

---

## ✨ Fitur

- 📊 **Dashboard Interaktif** — Visualisasi candlestick, moving average, dan prediksi
- 🤖 **Dual Model** — LSTM untuk sekuens jangka panjang + Prophet untuk tren & musiman
- 📉 **Teknis Indikator** — RSI (14), MACD (12/26/9), SMA (20/50), Bollinger Bands (20, 2σ), Volume SMA
- 📈 **Evaluasi Kuantitatif** — MAE, RMSE, MAPE, backtesting (sliding window 30 hari)
- ⏩ **Prediksi Masa Depan** — 30/60/90 hari ke depan dengan confidence interval
- 🔄 **Multi-Model Toggle** — Pilih LSTM / Prophet / Ensemble
- 📦 **Multi-Ticker** — Semua saham yang didukung Yahoo Finance
- 🔐 **Disclaimer** — Edukasional, bukan nasihat finansial

---

## 🛠️ Tech Stack

| Layer | Teknologi | Fungsi |
|---|---|---|
| **Deep Learning** | TensorFlow 2.15+ / Keras | LSTM neural network |
| **Time Series** | Prophet 1.1+ (Meta) | Tren & seasonal decomposition |
| **Data Source** | yfinance 0.2+ | Historical stock data |
| **Dashboard** | Streamlit 1.30+ | Interactive web UI |
| **Data Processing** | pandas 2.0+, numpy 1.24+ | Manipulation & computation |
| **Visualization** | Plotly 5.18+, matplotlib 3.7+ | Charts & plots |
| **ML Metrics** | scikit-learn 1.4+ | MAE, RMSE, MAPE evaluation |
| **Serialization** | joblib 1.3+ | Model & scaler persistence |
| **API** | FastAPI 0.110+, uvicorn | REST prediction endpoint |
| **Testing** | pytest 8.0+ | Unit & integration tests |

---

## 📦 Instalasi

```bash
# Clone repository
git clone https://github.com/fadil-iyad/stock-forecasting.git
cd stock-forecasting

# Buat virtual environment
python -m venv venv
source venv/bin/activate      # Linux / macOS
venv\Scripts\activate        # Windows

# Install semua dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### 1. Latih Model

```bash
# Latih LSTM saja
python train.py --ticker BBCA.JK --period 5y --model lstm

# Latih Prophet saja
python train.py --ticker BBCA.JK --period 5y --model prophet

# Latih keduanya (recommended)
python train.py --ticker BBCA.JK --period 5y --model all
```

**Parameter LSTM:**
- Lookback: 60 hari
- LSTM Units: 50 → 50 → Dense(25)
- Dropout: 0.2
- Optimizer: Adam (lr=0.001)
- Epochs: 50, Batch Size: 32

### 2. Jalankan Dashboard Streamlit

```bash
streamlit run app.py --server.port 8501 --server.headless true
```

Buka browser di `http://localhost:8501`

### 3. Jalankan API (Opsional)

```bash
uvicorn api:app --reload --port 8000
```

### 4. Jalankan Test

```bash
pytest tests/ -v --cov=src --cov-report=html
```

---

## 📂 Struktur Proyek

```
04-stock-forecasting/
│
├── PROJECT_BRIEF.md              # Dokumen brief proyek (ini)
├── README.md                     # Panduan proyek
├── requirements.txt              # Semua dependensi Python
├── .gitignore                    # Exclude: data, cache, model weights
│
├── app.py                        # Streamlit dashboard (entry point)
├── train.py                      # Script pelatihan model
│
├── src/
│   ├── __init__.py
│   ├── data_fetcher.py           # Wrapper yfinance
│   ├── feature_engineering.py    # RSI, MACD, SMA, Bollinger Bands
│   ├── lstm_model.py             # LSTM architecture & training
│   ├── prophet_model.py          # Prophet setup & training
│   ├── evaluation.py             # MAE, RMSE, MAPE, backtesting
│   └── visualization.py          # Candlestick, line, metrics plot
│
├── models/                       # Trained model artifacts
│   ├── lstm_model.h5             # LSTM weights
│   ├── prophet_model.pkl         # Prophet object
│   └── scaler.pkl                # Fitted MinMaxScaler
│
├── data/
│   ├── raw/                      # Raw yfinance CSV
│   └── processed/                # Feature-enriched CSV
│
├── notebooks/
│   ├── 01_eda.ipynb              # Exploratory Data Analysis
│   ├── 02_lstm_training.ipynb   # LSTM experimentation
│   └── 03_prophet_training.ipynb # Prophet experimentation
│
├── reports/
│   ├── figures/                  # Saved plots (PNG)
│   └── metrics.json             # Evaluation results
│
└── tests/
    ├── test_data_fetcher.py
    ├── test_feature_engineering.py
    ├── test_lstm_model.py
    └── test_evaluation.py
```

---

## 📊 Hasil Evaluasi

| Model | MAE | RMSE | MAPE |
|-------|-----|------|------|
| Naive (Last-Day) | — | — | — |
| Prophet | — | — | — |
| LSTM | — | — | — |
| Ensemble | — | — | — |

*[Lengkapi tabel dengan hasil aktual dari training — lihat reports/metrics.json]*

---

## 📈 Arsitektur LSTM

```
Input: (batch_size, 60, 1)     ← 60-day lookback window
  │
  ▼
LSTM(50, return_sequences=True) + Dropout(0.2)
  │
  ▼
LSTM(50) + Dropout(0.2)
  │
  ▼
Dense(25, activation='relu')
  │
  ▼
Dense(1)                       ← Predicted close price
```

---

## 🔬 Metrik Evaluasi

| Metrik | Formula | Interpretasi |
|---|---|---|
| **MAE** | $\frac{1}{n}\sum\|y_t - \hat{y}_t\|$ | Error absolut rata-rata |
| **RMSE** | $\sqrt{\frac{1}{n}\sum(y_t - \hat{y}_t)^2}$ | Penalti error besar |
| **MAPE** | $\frac{100}{n}\sum\|\frac{y_t - \hat{y}_t}{y_t}\|$ | Error dalam % |

**Backtesting:** Sliding window 30 hari — tidak ada data leakage (time-series split)

---

## 🙏 Acknowledgments

- Data historis disediakan oleh **[Yahoo Finance](https://finance.yahoo.com/)** via `yfinance`
- Model Prophet dikembangkan oleh **[Meta AI](https://facebook.github.io/prophet/)**
- Inspirasi arsitektur LSTM dari **[Shaikh et al., 2023]** — Stock Price Prediction Using LSTM
- Dashboard Streamlit terinspirasi dari komunitas **Streamlit Gallery**

---

## 📝 Disclaimer

⚠️ **PERINGATAN:** Proyek ini bersifat **edukasional dan riset**. Prediksi yang dihasilkan **BUKAN** nasihat finansial atau rekomendasi investasi. Kinerja masa lalu tidak menjamin hasil masa depan. Selalu konsultasikan dengan penasihat keuangan profesional sebelum membuat keputusan investasi.

---

Dibuat dengan ❤️ oleh **Fadil Iyad Rofid** · 2026
