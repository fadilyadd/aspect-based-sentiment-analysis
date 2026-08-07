"""Flask API for transliteration-en-id."""
from flask import Flask, request, jsonify
from src.pipeline import predict_words

app = Flask(__name__)
PROJECT = "transliteration-en-id"


@app.route("/health")
def health():
    return jsonify({"status": "ok", "project": PROJECT})


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json() or {}
    words = data.get("words", [])
    if not words:
        return jsonify({"error": "no words provided"}), 400
    return jsonify({"predictions": predict_words(words)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7055, debug=False)
