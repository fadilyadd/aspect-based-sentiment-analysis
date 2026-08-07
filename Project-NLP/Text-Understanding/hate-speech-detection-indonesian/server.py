"""Flask API for hate-speech-detection-indonesian."""
from flask import Flask, request, jsonify
from src.pipeline import predict

app = Flask(__name__)
PROJECT = "hate-speech-detection-indonesian"


@app.route("/health")
def health():
    return jsonify({"status": "ok", "project": PROJECT})


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json() or {}
    texts = data.get("texts") or ([data["text"]] if data.get("text") else [])
    if not texts:
        return jsonify({"error": "no texts provided"}), 400
    return jsonify({"predictions": predict(texts)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7045, debug=False)