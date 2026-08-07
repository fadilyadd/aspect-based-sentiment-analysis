"""Flask API server for energy consumption forecasting."""
import os
import sys
import json

import numpy as np
from flask import Flask, request, jsonify

# Ensure src is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models import EnergyModel

app = Flask(__name__)

MODEL_PATH = "models/energy_model.pkl"
PORT = 5016

# Feature names expected by the model (must match loader.py output)
FEATURE_NAMES = [
    "Global_reactive_power", "Voltage", "Global_intensity",
    "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
    "hour", "day_of_week", "month",
]


def load_model():
    model = EnergyModel(model_path=MODEL_PATH)
    loaded = model.load()
    if not loaded:
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run train.py first."
        )
    return model


model_instance = None


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy", "model": "energy_model"})


@app.route("/forecast", methods=["POST"])
def forecast():
    """Forecast energy consumption from features.

    Request JSON:
        {
            "Global_reactive_power": float,
            "Voltage": float,
            "Global_intensity": float,
            "Sub_metering_1": float,
            "Sub_metering_2": float,
            "Sub_metering_3": float,
            "hour": int (0-23),
            "day_of_week": int (0-6),
            "month": int (1-12)
        }
    """
    global model_instance
    if model_instance is None:
        model_instance = load_model()

    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON body provided"}), 400

        features = []
        missing = []
        for fname in FEATURE_NAMES:
            val = data.get(fname)
            if val is None:
                missing.append(fname)
                val = 0.0  # default fallback
            features.append(float(val))

        X = np.array(features).reshape(1, -1)

        prediction = model_instance.predict(X)[0]

        response = {
            "prediction": float(prediction),
            "unit": "kilowatts",
            "features": dict(zip(FEATURE_NAMES, features)),
        }
        if missing:
            response["_warnings"] = f"Missing fields filled with 0: {missing}"

        return jsonify(response)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/batch_forecast", methods=["POST"])
def batch_forecast():
    """Batch forecast for multiple records."""
    global model_instance
    if model_instance is None:
        model_instance = load_model()

    try:
        data = request.get_json()
        records = data.get("records", [])
        if not records:
            return jsonify({"error": "No records provided"}), 400

        predictions = []
        for rec in records:
            features = []
            for fname in FEATURE_NAMES:
                val = rec.get(fname, 0.0)
                features.append(float(val))
            X = np.array(features).reshape(1, -1)
            pred = model_instance.predict(X)[0]
            predictions.append({"id": rec.get("id", i), "prediction": float(pred)})

        return jsonify({"predictions": predictions, "count": len(predictions)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print(f"Starting Energy Consumption Forecasting API on port {PORT}")
    print(f"Endpoints: GET /health, POST /forecast, POST /batch_forecast")
    app.run(host="0.0.0.0", port=PORT, debug=False)
