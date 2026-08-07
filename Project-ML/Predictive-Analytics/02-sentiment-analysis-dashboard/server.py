"""
server.py — Sentiment Analysis Dashboard
Port: 5013
Run: python server.py
"""
from flask import Flask, request, jsonify
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from inference import predict_sentiment, load_model

app = Flask(__name__)
model, tokenizer = load_model()
model.eval()

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "text required"}), 400
    label, conf = predict_sentiment(text, model, tokenizer)
    return jsonify({"label": label, "confidence": round(conf, 4)})

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5013, debug=False)
