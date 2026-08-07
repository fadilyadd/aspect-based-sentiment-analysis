"""
Drug Consumption Classification — Flask API Server
Port: 5031
Endpoints: GET /health, POST /predict
"""
import os
import sys
import joblib
from flask import Flask, jsonify, request

app = Flask(__name__)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.models import DrugConsumptionModel
from src.loader import load_data

_model = None
_feature_names = None


def get_model():
    """Load model from disk or train new one."""
    global _model, _feature_names
    if _model is not None:
        return _model

    model_path = os.path.join(os.path.dirname(__file__), 'models', 'drug_classifier.pkl')

    if os.path.exists(model_path):
        _model = DrugConsumptionModel()
        _model.load(model_path)
        print(f"Loaded model from {model_path}")
    else:
        print("No saved model found. Training new model...")
        from src.pipeline import run
        result = run()
        _model = DrugConsumptionModel()
        _model.load(model_path)
        print(f"Trained and saved new model: accuracy={result['metrics']['test_accuracy']:.4f}")

    _, _, _feature_names = load_data()
    return _model


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({'status': 'healthy', 'service': 'drug-consumption-classification'})


@app.route('/predict', methods=['POST'])
def predict():
    """
    Classify drug consumption risk.
    Expected JSON:
    {
        "Age": 0.43,        # 0.21=18-24, 0.43=25-34, 0.57=35-44, 0.71=45-54, 0.86=55-64, 1.0=65+
        "Gender": 0,        # 0=Male, 1=Female
        "Education": 0.5,   # normalized education level (0-1)
        "Country": 0.5,     # normalized country score (0-1)
        "Ethnicity": 0.85,  # normalized ethnicity score (0-1)
        "Neuroticism": 0.1,   # personality trait (-0.5 to +0.5)
        "Extraversion": -0.1,  # personality trait (-0.5 to +0.5)
        "Openness": 0.2,      # personality trait (-0.5 to +0.5)
        "Agreeableness": -0.1, # personality trait (-0.5 to +0.5)
        "Conscientiousness": -0.2,  # personality trait (-0.5 to +0.5)
        "Impulsiveness": 0.3,  # personality trait (-0.5 to +0.5)
        "SensationSeeing": 0.2,  # personality trait (-0.5 to +0.5)
        "Caffeine": 4,      # 0-5 (0=never, 5=regularly)
        "Chocolate": 4      # 0-5 (0=never, 5=regularly)
    }
    """
    model = get_model()

    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400

        feature_cols = ['Age', 'Gender', 'Education', 'Country', 'Ethnicity',
                       'Neuroticism', 'Extraversion', 'Openness', 'Agreeableness',
                       'Conscientiousness', 'Impulsiveness', 'SensationSeeing',
                       'Caffeine', 'Chocolate']

        features = [[float(data.get(f, 0)) for f in feature_cols]]
        import numpy as np
        features_arr = np.array(features)

        prediction = int(model.predict(features_arr)[0])
        probabilities = model.predict_proba(features_arr)[0].tolist()
        confidence = float(np.max(probabilities))

        class_names = model._class_names
        predicted_label = class_names[prediction]

        # Risk assessment
        if prediction == 0:
            risk_level = "Low"
            risk_description = "Individual shows no significant history of drug use based on personality profile."
        elif prediction == 1:
            risk_level = "Moderate"
            risk_description = "Individual has tried drugs in the past. No recent use detected."
        else:
            risk_level = "Elevated"
            risk_description = "Individual shows recent drug use patterns. Further evaluation recommended."

        return jsonify({
            'predicted_class': prediction,
            'predicted_label': predicted_label,
            'probabilities': {
                class_names[i]: round(probabilities[i], 4)
                for i in range(len(class_names))
            },
            'confidence': round(confidence, 4),
            'risk_level': risk_level,
            'risk_description': risk_description,
            'input_features': {f: float(data.get(f, 0)) for f in feature_cols}
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("=" * 50)
    print("Drug Consumption Classification API")
    print("=" * 50)
    get_model()
    print("\nStarting server on 0.0.0.0:5031...")
    app.run(host='0.0.0.0', port=5031, debug=False)
