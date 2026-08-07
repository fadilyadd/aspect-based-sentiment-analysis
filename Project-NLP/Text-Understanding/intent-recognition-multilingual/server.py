"""Flask API for intent-recognition-multilingual."""
from flask import Flask, request, jsonify
from src.pipeline import recognize

app = Flask(__name__)
PROJECT = "intent-recognition-multilingual"


@app.route("/health")
def health():
    return jsonify({"status": "ok", "project": PROJECT})


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json() or {}
    queries = data.get("queries", [])
    if not queries:
        return jsonify({"error": "no queries provided"}), 400
    results = recognize(queries)
    return jsonify({"predictions": results})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7035, debug=False)