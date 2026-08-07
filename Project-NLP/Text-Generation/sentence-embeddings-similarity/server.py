"""Flask API for sentence-embeddings-similarity."""
from flask import Flask, request, jsonify
from src.pipeline import predict_pairs

app = Flask(__name__)
PROJECT = "sentence-embeddings-similarity"


@app.route("/health")
def health():
    return jsonify({"status": "ok", "project": PROJECT})


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json() or {}
    pairs = data.get("pairs", [])
    if not pairs:
        return jsonify({"error": "no pairs provided"}), 400
    return jsonify({"predictions": predict_pairs([(p["s1"], p["s2"]) for p in pairs])})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7053, debug=False)
