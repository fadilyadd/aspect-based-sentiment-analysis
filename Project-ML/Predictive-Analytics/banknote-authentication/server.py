"""Flask API server for banknote authentication."""
import os
from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)
PORT = 6004

scaler = None
model = None


def load_model():
    global scaler, model
    model_dir = os.path.join(os.path.dirname(__file__), "models")
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    model = joblib.load(os.path.join(model_dir, "model.pkl"))


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "banknote-authentication"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    features = data.get("features")
    if not features:
        return jsonify({"error": "features required"}), 400
    X = np.array(features).reshape(1, -1)
    label = model.predict(scaler.transform(X))[0]
    proba = model.predict_proba(scaler.transform(X))[0]
    labels = ["Real", "Fake"]
    return jsonify({"class": labels[label], "class_id": int(label),
                    "probability_fake": float(proba[1]),
                    "probability_real": float(proba[0]),
                    "features": features})


if __name__ == "__main__":
    load_model()
    print(f"Starting server on port {PORT}...")
    app.run(host="0.0.0.0", port=PORT, debug=False)
