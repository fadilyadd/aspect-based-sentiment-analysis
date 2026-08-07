#!/usr/bin/env python3
"""Flask API server for the toxic comment classifier."""
import os
import sys
from flask import Flask, request, jsonify

sys.path.insert(0, os.path.dirname(__file__))
from src.pipeline import ToxicCommentPipeline
from src.models import get_model_name

app = Flask(__name__)

PORT = 6006
MODEL_NAME = get_model_name()

# Initialize and auto-train pipeline
pipeline = ToxicCommentPipeline()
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

    text = data.get('text', '')
    if not text:
        return jsonify({"error": "'text' field is required"}), 400

    result = pipeline.predict(text)
    return jsonify(result)


if __name__ == '__main__':
    print(f"[server] Starting Toxic Comment Classifier API on port {PORT}...")
    app.run(host='0.0.0.0', port=PORT, debug=False)
