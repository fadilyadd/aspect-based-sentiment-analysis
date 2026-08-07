"""
Flask server for News Category Classification API.
Endpoints: GET /health, POST /predict
"""

import os
import sys
import joblib
from flask import Flask, request, jsonify

sys.path.insert(0, os.path.dirname(__file__))

app = Flask(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'news_category.pkl')
PORT = 6003

_model = None


def get_model():
    global _model
    if _model is None:
        if os.path.exists(MODEL_PATH):
            _model = joblib.load(MODEL_PATH)
            print(f"Model loaded from {MODEL_PATH}")
        else:
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run `python train.py` first."
            )
    return _model


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'model': 'news-category-classifier',
        'port': PORT,
    })


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON data provided'}), 400

    headline = data.get('headline', '').strip()
    description = data.get('description', '').strip()
    text = (headline + ' ' + description).strip()

    if not text:
        return jsonify({
            'error': 'Provide at least one of headline or description fields'
        }), 400

    try:
        model = get_model()
        pred = model.predict([text])[0]
        proba = model.predict_proba([text])[0]
        classes = list(model.classes_)
        confidence = float(max(proba))

        return jsonify({
            'headline': headline,
            'description': description,
            'text_used': text[:200],
            'prediction': pred,
            'confidence': round(confidence, 4),
            'probabilities': {cls: round(p, 4) for cls, p in zip(classes, proba)},
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print(f"Starting News Category Classification server on port {PORT}...")
    app.run(host='0.0.0.0', port=PORT, debug=False)
