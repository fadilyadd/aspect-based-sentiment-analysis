#!/usr/bin/env python3
"""Flask API server for image quality assessment on port 6032."""
import pickle
import numpy as np
from flask import Flask, request, jsonify
from src.loader import load_data
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

app = Flask(__name__)

MODEL_PATH = "models"
model_data = None


def load_models():
    global model_data
    with open(f"{MODEL_PATH}/random_forest_model.pkl", "rb") as f:
        model_data = pickle.load(f)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    features = data.get("features", [])
    if not features:
        # Try named fields
        feature_cols = model_data["feature_cols"]
        features = [data.get(col, 0) for col in feature_cols]

    model = model_data["model"]
    score = float(model.predict([features])[0])
    return jsonify({
        "quality_score": round(score, 2),
        "model": "random_forest",
    })


@app.route("/evaluate", methods=["POST"])
def evaluate():
    df = load_data(seed=42)
    fc = model_data["feature_cols"]
    X = df[fc].values
    y = df["quality_score"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = model_data["model"]
    model.fit(X_tr, y_tr)
    yp = model.predict(X_te)
    return jsonify({
        "model": "random_forest",
        "mae": round(mean_absolute_error(y_te, yp), 4),
        "rmse": round(np.sqrt(mean_squared_error(y_te, yp)), 4),
    })


if __name__ == "__main__":
    load_models()
    print("Starting Image Quality Assessment API on port 6032...")
    app.run(host="0.0.0.0", port=6032, debug=False)
