"""Flask API for speech-to-text-transcription."""
from flask import Flask, request, jsonify
from src.pipeline import transcribe

app = Flask(__name__)
PROJECT = "speech-to-text-transcription"


@app.route("/health")
def health():
    return jsonify({"status": "ok", "project": PROJECT})


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json() or {}
    features = data.get("features", [])
    if not features or len(features) != 39:
        return jsonify({"error": "expected 39 features"}), 400
    result = transcribe(features)
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7032, debug=False)
