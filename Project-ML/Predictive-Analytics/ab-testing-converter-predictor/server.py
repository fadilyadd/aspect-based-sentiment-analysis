"""Flask API server for A/B testing converter predictor."""
import os
import sys
import numpy as np
from flask import Flask, request, jsonify

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models import ABTestModel

app = Flask(__name__)

MODEL_DIR = "models"
PORT = 5017

FEATURE_NAMES = [
    "impression_count", "click_count", "avg_bid", "avg_quality_score",
    "landing_page_score", "device_type", "traffic_source",
    "day_of_week", "hour_of_day",
]

model_instance = None


def load_model():
    global model_instance
    if model_instance is None:
        model_instance = ABTestModel(model_dir=MODEL_DIR)
        loaded = model_instance.load()
        if not loaded:
            raise FileNotFoundError(
                f"Models not found in {MODEL_DIR}. Run train.py first."
            )
    return model_instance


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy", "model": "abtest_model"})


@app.route("/predict", methods=["POST"])
def predict():
    """Predict conversion outcome (binary) from features.

    Request JSON:
        {
            "impression_count": int,
            "click_count": int,
            "avg_bid": float,
            "avg_quality_score": float,
            "landing_page_score": float,
            "device_type": int (0=desktop, 1=mobile, 2=tablet, 3=other),
            "traffic_source": int (0=organic, 1=paid, 2=social, 3=email, 4=referral),
            "day_of_week": int (0-6),
            "hour_of_day": int (0-23)
        }
    """
    try:
        model = load_model()
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON body provided"}), 400

        features = []
        missing = []
        for fname in FEATURE_NAMES:
            val = data.get(fname)
            if val is None:
                missing.append(fname)
                val = 0.0
            features.append(float(val))

        X = np.array(features).reshape(1, -1)
        pred = int(model.predict_binary(X)[0])
        prob = float(model.predict_proba(X)[0])

        response = {
            "prediction": pred,
            "probability": prob,
            "features": dict(zip(FEATURE_NAMES, features)),
        }
        if missing:
            response["_warnings"] = f"Missing fields filled with 0: {missing}"

        return jsonify(response)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/forecast", methods=["POST"])
def forecast():
    """Forecast conversion rate (regression) from features."""
    try:
        model = load_model()
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON body provided"}), 400

        features = []
        for fname in FEATURE_NAMES:
            val = data.get(fname, 0.0)
            features.append(float(val))

        X = np.array(features).reshape(1, -1)
        rate = float(model.predict_rate(X)[0])

        return jsonify({
            "conversion_rate": rate,
            "unit": "proportion (0-1)",
            "features": dict(zip(FEATURE_NAMES, features)),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/batch_predict", methods=["POST"])
def batch_predict():
    """Batch prediction for multiple records."""
    try:
        model = load_model()
        data = request.get_json()
        records = data.get("records", [])
        if not records:
            return jsonify({"error": "No records provided"}), 400

        predictions = []
        for i, rec in enumerate(records):
            features = [float(rec.get(fname, 0.0)) for fname in FEATURE_NAMES]
            X = np.array(features).reshape(1, -1)
            pred = int(model.predict_binary(X)[0])
            prob = float(model.predict_proba(X)[0])
            rate = float(model.predict_rate(X)[0])
            predictions.append({
                "id": rec.get("id", i),
                "is_converting": pred,
                "probability": prob,
                "conversion_rate": rate,
            })

        return jsonify({"predictions": predictions, "count": len(predictions)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print(f"Starting A/B Testing Converter API on port {PORT}")
    print(f"Endpoints: GET /health, POST /predict, POST /forecast, POST /batch_predict")
    app.run(host="0.0.0.0", port=PORT, debug=False)
