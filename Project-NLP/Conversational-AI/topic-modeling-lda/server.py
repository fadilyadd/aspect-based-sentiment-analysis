"""Flask API for topic-modeling-lda."""
from flask import Flask, request, jsonify
from src.pipeline import predict

app = Flask(__name__)
PROJECT = "topic-modeling-lda"


@app.route("/health")
def health():
    return jsonify({"status": "ok", "project": PROJECT})


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json() or {}
    texts = data.get("texts", [])
    if not texts:
        return jsonify({"error": "no texts provided"}), 400
    results = predict(texts)
    return jsonify({"predictions": results})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7031, debug=False)
