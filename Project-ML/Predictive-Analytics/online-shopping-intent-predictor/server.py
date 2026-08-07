"""
Flask API server for Online Shopping Intent Predictor.
Port: 5026
Endpoints: GET /health, POST /predict
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
from flask import Flask, jsonify, request
from src.models import ShoppingIntentModel
from src.loader import load_data

app = Flask(__name__)
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'shopping_intent.pkl')

def get_model():
    model = ShoppingIntentModel(model_path=MODEL_PATH)
    if os.path.exists(MODEL_PATH):
        model.load()
    else:
        print("No saved model found — training from scratch...")
        from src.pipeline import Pipeline
        pipeline = Pipeline()
        pipeline.run()
        model = pipeline.model
    return model

model_instance = None

@app.before_request
def init_model():
    global model_instance
    if model_instance is None:
        model_instance = get_model()

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'service': 'online-shopping-intent-predictor'})

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON data provided'}), 400
    result = model_instance.predict(data)
    return jsonify({
        'prediction': result['prediction'],
        'probability': result['probability'],
        'label': 'Purchase' if result['prediction'] == 1 else 'No Purchase'
    })

if __name__ == '__main__':
    print("Starting Online Shopping Intent Predictor API on port 5026...")
    app.run(host='0.0.0.0', port=5026, debug=False)
