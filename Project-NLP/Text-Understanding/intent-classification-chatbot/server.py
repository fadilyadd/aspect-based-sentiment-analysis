import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify
from src.models import IntentModel
from src.loader import load_data

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "intent_model.pkl")
model = None


def get_model():
    global model
    if model is None:
        if os.path.exists(MODEL_PATH):
            model = IntentModel().load(MODEL_PATH)
            print(f"[server] Loaded model from {MODEL_PATH}")
        else:
            print("[server] No saved model found, training from scratch...")
            from src.pipeline import Pipeline
            X, y, _ = load_data()
            model = IntentModel()
            train_pipe = Pipeline(model)
            metrics, _, _, _ = train_pipe.run(X, y)
            model.save(MODEL_PATH)
            print(f"[server] Training complete. Accuracy: {metrics['accuracy']:.4f}")
    return model


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"})


@app.route("/classify", methods=["POST"])
def classify():
    data = request.get_json(force=True)
    message = data.get("message", "")
    if not message:
        return jsonify({"error": "No message provided"}), 400

    clf = get_model()
    pred = clf.predict([message])[0]
    proba = clf.predict_proba([message])[0]

    intent_scores = {
        cls: round(float(p), 4)
        for cls, p in zip(clf.classes_, proba)
    }

    return jsonify({
        "message": message,
        "intent": pred,
        "confidence": float(max(proba)),
        "all_scores": intent_scores,
    })


if __name__ == "__main__":
    port = 6007
    print(f"[server] Starting Intent Classification server on port {port} ...")
    app.run(host="0.0.0.0", port=port, debug=False)
