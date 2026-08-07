#!/usr/bin/env python3
"""Flask API server for student performance prediction on port 6035."""
import pickle
from flask import Flask, request, jsonify
from src.loader import load_data
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

app = Flask(__name__)

MODEL_PATH = "models"
dt_data, rf_data = None, None


def load_models():
    global dt_data, rf_data
    with open(f"{MODEL_PATH}/decision_tree_model.pkl", "rb") as f:
        dt_data = pickle.load(f)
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
    features = [[data.get(col, 0) for col in fc]]

    if model_name == "decision_tree":
        model = dt_data["model"]
    else:
        model = rf_data["model"]

    pred = int(model.predict(features)[0])
    proba = model.predict_proba(features)[0]
    prob = float(max(proba))

    return jsonify({
        "prediction": "pass" if pred == 1 else "fail",
        "probability": round(prob, 4),
        "model": model_name,
    })


@app.route("/evaluate", methods=["POST"])
def evaluate():
    df = load_data(seed=42)
    fc = rf_data["feature_cols"]
    X = df[fc].values
    y = df["pass"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = rf_data["model"]
    rf.fit(X_tr, y_tr)
    yp = rf.predict(X_te)

    return jsonify({
        "model": "random_forest",
        "accuracy": round(accuracy_score(y_te, yp), 4),
        "f1": round(f1_score(y_te, yp), 4),
    })


if __name__ == "__main__":
    load_models()
    print("Starting Student Performance Prediction API on port 6035...")
    app.run(host="0.0.0.0", port=6035, debug=False)
