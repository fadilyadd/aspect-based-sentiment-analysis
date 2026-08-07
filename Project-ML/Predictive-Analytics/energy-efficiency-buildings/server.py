"""API server for Energy Efficiency Buildings. Port 6015."""
from flask import Flask, request, jsonify
from flask_cors import CORS
from src.pipeline import load_models, predict
from src.loader import FEATURE_COLS

app = Flask(__name__)
CORS(app)

model = load_models('models')


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/predict', methods=['POST'])
def serve_predict():
    data = request.get_json()
    try:
        features = [float(data[f]) for f in FEATURE_COLS]
        result = predict(model, features)
        return jsonify({'prediction': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    print("Starting Energy Efficiency API on port 6015...")
    app.run(host='0.0.0.0', port=6015, debug=False)
