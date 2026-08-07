#!/usr/bin/env python3
"""Flask API server for the fake news detector."""
import os
import sys
from flask import Flask, request, jsonify

sys.path.insert(0, os.path.dirname(__file__))
from src.pipeline import FakeNewsPipeline
from src.models import get_model_name

app = Flask(__name__)

PORT = 6004
MODEL_NAME = get_model_name()

# Initialize and auto-train pipeline
pipeline = FakeNewsPipeline()
pipeline.run()


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "healthy",
        "model": MODEL_NAME,
    })


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON data provided"}), 400

    title = data.get('title', '')
    text = data.get('text', '')
    if not title and not text:
        return jsonify({"error": "Either 'title' or 'text' field is required"}), 400

    result = pipeline.predict(title, text)
    return jsonify(result)


if __name__ == '__main__':
    print(f"[server] Starting Fake News Detector API on port {PORT}...")
    app.run(host='0.0.0.0', port=PORT, debug=False)
