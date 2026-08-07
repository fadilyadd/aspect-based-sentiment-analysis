"""Flask API for text-style-transfer."""
from flask import Flask, request, jsonify
from src.pipeline import predict_texts

app = Flask(__name__)
PROJECT = "text-style-transfer"


@app.route("/health")
def health():
    return jsonify({"status": "ok", "project": PROJECT})


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json() or {}
    items = data.get("items", [])
    if not items:
        return jsonify({"error": "no items provided"}), 400
    return jsonify({"predictions": predict_texts(items)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7054, debug=False)
