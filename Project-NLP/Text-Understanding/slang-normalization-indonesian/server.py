"""Flask API for slang-normalization-indonesian."""
from flask import Flask, request, jsonify
from src.pipeline import normalize

app = Flask(__name__)
PROJECT = "slang-normalization-indonesian"


@app.route("/health")
def health():
    return jsonify({"status": "ok", "project": PROJECT})


@app.route("/normalize", methods=["POST"])
def normalize_route():
    data = request.get_json() or {}
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "no text provided"}), 400
    result = normalize(text)
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7034, debug=False)
