"""Flask API server for music recommendation engine."""
import os
import sys
import numpy as np
from flask import Flask, request, jsonify

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models import MusicRecommender
from src.loader import load_data

app = Flask(__name__)

MODEL_DIR = "models"
DATA_DIR = "data"
PORT = 5018

model_instance = None
data_instance = None


def get_model_and_data():
    global model_instance, data_instance
    if model_instance is None:
        # Load data for encoders
        data_instance = load_data(data_dir=DATA_DIR, n_users=1000, n_songs=5000, n_interactions=50000)
        model_instance = MusicRecommender(model_dir=MODEL_DIR)
        loaded = model_instance.load()
        if not loaded:
            raise FileNotFoundError(
                f"Models not found in {MODEL_DIR}. Run train.py first."
            )
        # Attach encoders from loaded data
        model_instance.song_encoder = data_instance["song_encoder"]
        model_instance.user_encoder = data_instance["user_encoder"]
        model_instance.song_feature_matrix = data_instance["song_features_scaled"]
    return model_instance, data_instance


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy", "model": "music_recommender"})


@app.route("/recommend", methods=["POST"])
def recommend():
    """Get personalized song recommendations for a user.

    Request JSON:
        {
            "user_id": "user_0",
            "n": 10
        }
    """
    try:
        model, _ = get_model_and_data()
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON body provided"}), 400

        user_id = data.get("user_id", "user_0")
        n = int(data.get("n", 10))

        recommendations = model.recommend_for_user(user_id, n_recommendations=n)

        return jsonify({
            "user_id": user_id,
            "recommendations": recommendations,
            "count": len(recommendations),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/similar", methods=["POST"])
def similar():
    """Find similar songs based on content features.

    Request JSON:
        {
            "song_id": "song_0",
            "n": 10
        }
    """
    try:
        model, _ = get_model_and_data()
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON body provided"}), 400

        song_id = data.get("song_id", "song_0")
        n = int(data.get("n", 10))

        if model.song_encoder is None:
            return jsonify({"error": "Song encoder not loaded"}), 500

        if song_id not in model.song_encoder.classes_:
            return jsonify({"error": f"Song '{song_id}' not found"}), 404

        song_idx = int(model.song_encoder.transform([song_id])[0])
        similar_songs = model.similar_songs(song_idx, n=n)

        return jsonify({
            "song_id": song_id,
            "similar": similar_songs,
            "count": len(similar_songs),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict_rating", methods=["POST"])
def predict_rating():
    """Predict a rating for a user-song pair.

    Request JSON:
        {
            "user_id": "user_0",
            "song_id": "song_0"
        }
    """
    try:
        model, _ = get_model_and_data()
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON body provided"}), 400

        user_id = data.get("user_id")
        song_id = data.get("song_id")

        rating = model.predict_rating(user_id, song_id)

        return jsonify({
            "user_id": user_id,
            "song_id": song_id,
            "predicted_rating": float(rating),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print(f"Starting Music Recommendation API on port {PORT}")
    print(f"Endpoints: GET /health, POST /recommend, POST /similar, POST /predict_rating")
    app.run(host="0.0.0.0", port=PORT, debug=False)
