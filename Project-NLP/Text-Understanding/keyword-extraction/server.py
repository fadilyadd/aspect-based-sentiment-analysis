"""Flask API for keyword-extraction."""
from flask import Flask, request, jsonify
from src.pipeline import predict

app = Flask(__name__)
PROJECT = "keyword-extraction"


@app.route("/health")
def health():
    return jsonify({"status": "ok", "project": PROJECT})


@app.route("/keywords", methods=["POST"])
def keywords_route():
    data = request.get_json() or {}
    text = data.get("text")
    top_k = int(data.get("top_k", 5))
    if text:
        return jsonify({"keywords": predict([text], top_k=top_k)[0]})
    texts = data.get("texts", [])
    if not texts:
        return jsonify({"error": "no text provided"}), 400
    return jsonify({"keywords": predict(texts, top_k=top_k)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7046, debug=False)