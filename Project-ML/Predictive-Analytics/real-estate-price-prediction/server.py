"""Flask server for Real Estate Price Prediction API."""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from flask import Flask, request, jsonify
from src.models import RealEstatePriceModel

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'real_estate_price.pkl')
FEATURE_NAMES = [
    'area_sqft', 'bedrooms', 'bathrooms', 'location_score',
    'age_years', 'garage_spaces', 'pool', 'basement',
    'year_built', 'lot_size', 'stories', 'heating_type', 'cooling_type'
]


def get_model():
    """Load model from disk or train a new one."""
    if os.path.exists(MODEL_PATH):
        model = RealEstatePriceModel()
        model.load(MODEL_PATH)
        return model
    else:
        print("No saved model found. Training new model...")
        from src.pipeline import Pipeline
        pipeline = Pipeline()
        pipeline.run()
        return pipeline.model


model_instance = None


def init_model():
    global model_instance
    model_instance = get_model()


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({'status': 'healthy'})


@app.route('/predict', methods=['POST'])
def predict():
    """Prediction endpoint."""
    try:
        data = request.get_json()
        
        if 'features' not in data:
            return jsonify({'error': 'Missing "features" key in request'}), 400
        
        features = data['features']
        
        for fname in FEATURE_NAMES:
            if fname not in features:
                return jsonify({'error': f'Missing feature: {fname}'}), 400
        
        X = np.array([[features[f] for f in FEATURE_NAMES]])
        
        pred = model_instance.predict(X)[0]
        
        return jsonify({
            'prediction': float(pred),
            'price_formatted': f"${pred:,.0f}",
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    init_model()
    print("Starting Real Estate Price API on port 5025...")
    app.run(host='0.0.0.0', port=5025, debug=False)
