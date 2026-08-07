import os
import joblib
from flask import Flask, request, jsonify

app = Flask(__name__)

MODEL_PATH = "models/random_forest.pkl"
PORT = 6022

try:
    model = joblib.load(MODEL_PATH)
except Exception:
    import warnings
    warnings.warn(f"Model not found at {MODEL_PATH}. Run train.py first.")
    model = None


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500
    data = request.get_json()
    if not data:
        return jsonify({"error": "No input data"}), 400

    import pandas as pd
    df = pd.DataFrame([data])
    pred = model.predict(df)[0]
    return jsonify({"predicted_price": round(float(pred), 2)})


if __name__ == "__main__":
    print(f"Server starting on port {PORT}")
    app.run(host="0.0.0.0", port=PORT, debug=False)
