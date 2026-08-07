"""
train.py — Script Pelatihan Model Prediksi Harga Saham
=======================================================
Mendukung: LSTM, Prophet, atau keduanya (--model all)

Penggunaan:
    python train.py --ticker BBCA.JK --period 5y --model all
    python train.py --ticker AAPL --period 5y --model lstm
    python train.py --ticker GOOGL --period 2y --model prophet

Output:
    models/lstm_model.h5
    models/prophet_model.pkl
    models/scaler.pkl
    reports/metrics.json
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from tqdm import tqdm

# ── Project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

# ── Source modules ────────────────────────────────────────────────────────────
from data_fetcher import fetch_stock_data
from feature_engineering import add_technical_indicators
from lstm_model import build_lstm, train_lstm, save_lstm_model
try:
    from prophet_model import build_prophet, train_prophet, save_prophet_model
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
try:
    from evaluation import evaluate_model
    EVALUATION_AVAILABLE = True
except ImportError:
    EVALUATION_AVAILABLE = False

warnings.filterwarnings("ignore")

# ── Hyperparameters ───────────────────────────────────────────────────────────
LSTM_PARAMS = {
    "lookback": 60,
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
    "seasonality_mode": "multiplicative",
}


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Latih model prediksi harga saham (LSTM / Prophet / All)"
    )
    parser.add_argument(
        "--ticker", type=str, default="BBCA.JK",
        help="Yahoo Finance ticker (contoh: BBCA.JK, AAPL, MSFT)"
    )
    parser.add_argument(
        "--period", type=str, default="5y",
        help="Rentang data: 1d,5d,1mo,3mo,6mo,1y,2y,5y,10y,ytd,max"
    )
    parser.add_argument(
        "--model", type=str, default="all",
        choices=["lstm", "prophet", "all"],
        help="Model yang akan dilatih"
    )
    parser.add_argument(
        "--output_dir", type=str, default="models",
        help="Direktori penyimpanan model"
    )
    return parser.parse_args()


# ── Main pipeline ─────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    print(f"\n{'='*64}")
    print(f"  📈  STOCK PRICE FORECASTING — TRAINING PIPELINE")
    print(f"{'='*64}")
    print(f"  Ticker   : {args.ticker}")
    print(f"  Period   : {args.period}")
    print(f"  Model    : {args.model.upper()}")
    print(f"  Output   : {args.output_dir}/")
    print(f"{'='*64}\n")

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("reports/figures", exist_ok=True)

    # ── Step 1: Data Fetching ──────────────────────────────────────────────
    print("[1/5] 📡 Mengambil data historis dari Yahoo Finance...")
    try:
        df = fetch_stock_data(ticker=args.ticker, period=args.period)
        # Save raw data
        raw_path = f"data/raw/{args.ticker.replace('.', '_')}_{args.period}.csv"
        df.to_csv(raw_path)
        print(f"      ✓ Data diterima  : {len(df):,} baris")
        print(f"      ✓ Rentang        : {df.index[0].date()} → {df.index[-1].date()}")
        print(f"      ✓ Terakhir disimpan ke: {raw_path}")
    except Exception as e:
        print(f"      ✗ Gagal mengambil data: {e}")
        sys.exit(1)

    # ── Step 2: Feature Engineering ──────────────────────────────────────
    print("\n[2/5] 🔧 Feature Engineering...")
    try:
        df_ta = add_technical_indicators(df.copy())
        # Save processed data
        processed_path = f"data/processed/{args.ticker.replace('.', '_')}_{args.period}_ta.csv"
        df_ta.to_csv(processed_path)
        print(f"      ✓ Kolom total    : {df_ta.shape[1]}")
        print(f"      ✓ Kolom baru     : RSI, MACD, SMA_20, SMA_50, BB_upper, BB_lower, Volume_SMA")
        print(f"      ✓ Terakhir disimpan ke: {processed_path}")
    except Exception as e:
        print(f"      ✗ Feature engineering gagal: {e}")
        sys.exit(1)

    results = {"ticker": args.ticker, "period": args.period}

    # ── Step 3: Train LSTM ────────────────────────────────────────────────
    lstm_metrics = None
    if args.model in ["lstm", "all"]:
        print("\n[3/5] 🧠 Melatih model LSTM...")
        print(f"      Lookback     : {LSTM_PARAMS['lookback']} hari")
        print(f"      LSTM Units   : {LSTM_PARAMS['lstm_units_1']} → {LSTM_PARAMS['lstm_units_2']}")
        print(f"      Dropout      : {LSTM_PARAMS['dropout_rate']}")
        print(f"      LR           : {LSTM_PARAMS['learning_rate']}")
        print(f"      Epochs       : {LSTM_PARAMS['epochs']}")
        print(f"      Batch Size   : {LSTM_PARAMS['batch_size']}")
        try:
            lstm_metrics = train_lstm(df_ta, LSTM_PARAMS, output_dir=args.output_dir, ticker=args.ticker)
            print(f"\n      ┌─────────────────────────────────┐")
            print(f"      │  LSTM — Evaluation Metrics     │")
            print(f"      ├─────────────────────────────────┤")
            print(f"      │  MAE  : {lstm_metrics['MAE']:>10.4f}         │")
            print(f"      │  RMSE : {lstm_metrics['RMSE']:>10.4f}         │")
            print(f"      │  MAPE : {lstm_metrics['MAPE']:>10.2f}%         │")
            print(f"      └─────────────────────────────────┘")
            results["lstm_metrics"] = lstm_metrics
        except Exception as e:
            print(f"      ✗ LSTM training gagal: {e}")
            results["lstm_metrics"] = {"error": str(e)}

    # ── Step 4: Train Prophet ──────────────────────────────────────────────
    prophet_metrics = None
    if args.model in ["prophet", "all"]:
        if not PROPHET_AVAILABLE:
            print("   ⚠️  Prophet tidak tersedia (pip install prophet). Skip Prophet.")
        else:
            print("\n[4/5] 📆 Melatih model Prophet...")
            print(f"      Yearly seas. : {PROPHET_PARAMS['yearly_seasonality']}")
            print(f"      Weekly seas. : {PROPHET_PARAMS['weekly_seasonality']}")
            print(f"      Changepoint   : {PROPHET_PARAMS['changepoint_prior_scale']}")
            try:
                prophet_metrics = train_prophet(df, PROPHET_PARAMS, output_dir=args.output_dir)
                print(f"\n      ┌─────────────────────────────────┐")
                print(f"      │  Prophet — Evaluation Metrics  │")
                print(f"      ├─────────────────────────────────┤")
                print(f"      │  MAE  : {prophet_metrics['MAE']:>10.4f}         │")
                print(f"      │  RMSE : {prophet_metrics['RMSE']:>10.4f}         │")
                print(f"      │  MAPE : {prophet_metrics['MAPE']:>10.2f}%         │")
                print(f"      └─────────────────────────────────┘")
                results["prophet_metrics"] = prophet_metrics
            except Exception as e:
                print(f"      ✗ Prophet training gagal: {e}")
                results["prophet_metrics"] = {"error": str(e)}

    # ── Step 5: Save results ──────────────────────────────────────────────
    print("\n[5/5] 💾 Menyimpan hasil evaluasi...")
    results["lstm_params"] = {k: str(v) for k, v in LSTM_PARAMS.items()}
    results["prophet_params"] = PROPHET_PARAMS
    results["generated_at"] = str(pd.Timestamp.now())

    os.makedirs("reports", exist_ok=True)
    with open("reports/metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"      ✓ Metrics disimpan ke: reports/metrics.json")

    print(f"\n{'='*64}")
    print(f"  ✅ PELATIHAN SELESAI — {args.ticker}")
    print(f"  Model tersimpan di: {args.output_dir}/")
    print(f"{'='*64}\n")


if __name__ == "__main__":
    main()
