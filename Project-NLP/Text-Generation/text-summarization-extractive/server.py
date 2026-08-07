#!/usr/bin/env python3
"""text-summarization-extractive — Flask API Server"""
import os, sys, joblib
from flask import Flask, jsonify, request
sys.path.insert(0, os.path.dirname(__file__))
from src.models import SummarizerModel

app = Flask(__name__)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "summarizer.pkl")


def get_model():
    model = SummarizerModel(top_k=3)
    if os.path.exists(MODEL_PATH):
        model.load(MODEL_PATH)
    return model


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model": "text-summarization-extractive"})


@app.route("/summarize", methods=["POST"])
def summarize():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON data"}), 400
    try:
        text = data.get("text", "")
        top_k = data.get("top_k", 3)
        model = SummarizerModel(top_k=top_k)
        summary = model.summarize(text)
        return jsonify({
            "original_sentences": len(model._tokenize(text)),
            "summary_sentences": len(summary),
            "summary": summary,
            "compression": round(len(summary) / max(len(model._tokenize(text)), 1), 4),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 6009))
    app.run(host="0.0.0.0", port=port, debug=False)
