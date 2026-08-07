"""Flask API for spelling-correction-grammar."""
from flask import Flask, request, jsonify
from src.pipeline import correct

app = Flask(__name__)
PROJECT = "spelling-correction-grammar"


@app.route("/health")
def health():
    return jsonify({"status": "ok", "project": PROJECT})


@app.route("/correct", methods=["POST"])
def correct_route():
    data = request.get_json() or {}
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "no text provided"}), 400
    corrected = correct(text)
    return jsonify({"original": text, "corrected": corrected})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7033, debug=False)
