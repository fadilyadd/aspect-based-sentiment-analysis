"""
server.py — Stock Price Forecasting (LSTM)
Port: 5015
Run: python server.py
"""
from flask import Flask, request, jsonify
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

# Keras version compat: patch mse metric
import keras
keras.metrics.mse = keras.metrics.MeanSquaredError()
keras.metrics.mean_squared_error = keras.metrics.MeanSquaredError()

from lstm_model import predict_lstm
from data_fetcher import fetch_stock_data

app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    ticker = data.get("ticker", "BBCA.JK")
    days = int(data.get("days", 30))
    try:
        df = fetch_stock_data(ticker)
        preds = predict_lstm(df, future_days=days).tolist()
        return jsonify({"ticker": ticker, "predictions": [round(p, 2) for p in preds]})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5015, debug=False)
