"""Flask API for language-model-finetuning."""
from flask import Flask, request, jsonify
from src.pipeline import predict

app = Flask(__name__)
PROJECT = "language-model-finetuning"


@app.route("/health")
def health():
    return jsonify({"status": "ok", "project": PROJECT})


@app.route("/evaluate", methods=["POST"])
def evaluate_route():
    data = request.get_json() or {}
    pairs = data.get("pairs") or (
        [{"prompt": data["prompt"], "completion": data["completion"]}] if data.get("prompt") else []
    )
    if not pairs:
        return jsonify({"error": "no pairs provided"}), 400
    return jsonify({"predictions": predict(pairs)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7047, debug=False)