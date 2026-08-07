#!/usr/bin/env python3
"""Flask API server for demand forecasting on port 6034."""
import pickle
import numpy as np
from flask import Flask, request, jsonify
from src.loader import load_data
from sklearn.model_selection import train_test_split

app = Flask(__name__)

MODEL_PATH = "models"
lr_data, rf_data = None, None


def load_models():
    global lr_data, rf_data
    with open(f"{MODEL_PATH}/linear_regression_model.pkl", "rb") as f:
        lr_data = pickle.load(f)
    with open(f"{MODEL_PATH}/random_forest_model.pkl", "rb") as f:
        rf_data = pickle.load(f)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    model_name = data.get("model", "random_forest")
    fc = rf_data["feature_cols"]
    features = [data.get(col, 0) for col in fc]

    if model_name == "linear_regression":
        model = lr_data["model"]
    else:
        model = rf_data["model"]

    sales = float(model.predict([features])[0])
    return jsonify({
        "predicted_sales": round(sales, 2),
        "model": model_name,
    })


@app.route("/evaluate", methods=["POST"])
def evaluate():
    from sklearn.metrics import mean_absolute_error
    df = load_data(seed=42)
    fc = rf_data["feature_cols"]
    X = df[fc].values
    y = df["sales"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = rf_data["model"]
    rf.fit(X_tr, y_tr)
    yp = rf.predict(X_te)

    mask = y_te != 0
    mape_val = float(np.mean(np.abs((y_te[mask] - yp[mask]) / y_te[mask])) * 100)

    return jsonify({
        "model": "random_forest",
        "mae": round(mean_absolute_error(y_te, yp), 4),
        "mape": round(mape_val, 2),
    })


if __name__ == "__main__":
    load_models()
    print("Starting Demand Forecasting API on port 6034...")
    app.run(host="0.0.0.0", port=6034, debug=False)
