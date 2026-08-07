"""Flask API for multilingual-translation."""
from flask import Flask, request, jsonify
from src.pipeline import predict

app = Flask(__name__)
PROJECT = "multilingual-translation"


@app.route("/health")
def health():
    return jsonify({"status": "ok", "project": PROJECT})


@app.route("/translate", methods=["POST"])
def translate_route():
    data = request.get_json() or {}
    texts = data.get("texts") or ([data["text"]] if data.get("text") else [])
    if not texts:
        return jsonify({"error": "no text provided"}), 400
    return jsonify({"predictions": predict(texts)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7048, debug=False)