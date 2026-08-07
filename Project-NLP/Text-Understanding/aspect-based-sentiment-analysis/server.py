"""Flask API for aspect-based-sentiment-analysis."""
from flask import Flask, request, jsonify
from src.pipeline import predict_texts

app = Flask(__name__)
PROJECT = "aspect-based-sentiment-analysis"


@app.route("/health")
def health():
    return jsonify({"status": "ok", "project": PROJECT})


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json() or {}
    texts = data.get("texts", [])
    if not texts:
        return jsonify({"error": "no texts provided"}), 400
    results = predict_texts(texts)
    return jsonify({"predictions": results})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7041, debug=False)