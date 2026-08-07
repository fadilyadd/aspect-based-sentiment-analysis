"""Flask API for document-classification-legal."""
from flask import Flask, request, jsonify
from src.pipeline import predict_docs

app = Flask(__name__)
PROJECT = "document-classification-legal"


@app.route("/health")
def health():
    return jsonify({"status": "ok", "project": PROJECT})


@app.route("/classify", methods=["POST"])
def classify_route():
    data = request.get_json() or {}
    texts = data.get("texts", [])
    if not texts:
        return jsonify({"error": "no texts provided"}), 400
    results = predict_docs(texts)
    return jsonify({"predictions": results})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7043, debug=False)