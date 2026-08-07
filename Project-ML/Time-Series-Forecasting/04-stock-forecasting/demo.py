"""
demo.py — Stock Price Forecasting (LSTM)
Port: 5015
Run: python demo.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from lstm_model import predict_lstm
from data_fetcher import fetch_stock_data

def main():
    ticker = "BBCA.JK"
    df = fetch_stock_data(ticker)
    preds = predict_lstm(df, future_days=5)
    print(f"LSTM predictions for {ticker}:")
    for i, p in enumerate(preds, 1):
        print(f"  Day {i}: IDR {p:,.2f}")

if __name__ == "__main__":
    main()
