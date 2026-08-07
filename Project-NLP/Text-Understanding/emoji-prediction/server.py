import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify
from src.models import EmojiModel
from src.loader import load_data

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "emoji_model.pkl")
model = None


def get_model():
    global model
    if model is None:
        if os.path.exists(MODEL_PATH):
            model = EmojiModel().load(MODEL_PATH)
            print(f"[server] Loaded model from {MODEL_PATH}")
        else:
            print("[server] No saved model found, training from scratch...")
            from src.pipeline import Pipeline
            X, y, _ = load_data()
            model = EmojiModel()
            train_pipe = Pipeline(model)
            metrics, _, _, _ = train_pipe.run(X, y)
            model.save(MODEL_PATH)
            print(f"[server] Training complete. Accuracy: {metrics['accuracy']:.4f}")
    return model


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "No text provided"}), 400

    clf = get_model()
    pred = clf.predict([text])[0]
    proba = clf.predict_proba([text])[0]

    category_scores = {
        cls: round(float(p), 4)
        for cls, p in zip(clf.classes_, proba)
    }

    return jsonify({
        "text": text,
        "emoji_category": pred,
        "confidence": float(max(proba)),
        "all_scores": category_scores,
    })


if __name__ == "__main__":
    port = 6008
    print(f"[server] Starting Emoji Prediction server on port {port} ...")
    app.run(host="0.0.0.0", port=port, debug=False)
