#!/usr/bin/env python3
"""Flask API server for collaborative filtering recommendation on port 6033."""
import pickle
from flask import Flask, request, jsonify

app = Flask(__name__)

MODEL_PATH = "models"
model_data = None


def load_models():
    global model_data
    with open(f"{MODEL_PATH}/svd_model.pkl", "rb") as f:
        model_data = pickle.load(f)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    user_id = int(data.get("user_id", 0))
    item_id = int(data.get("item_id", 0))
    model = model_data["model"]
    rating = model.predict(user_id, item_id)
    return jsonify({
        "predicted_rating": round(rating, 2),
        "model": "svd",
    })


@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json()
    user_id = int(data.get("user_id", 0))
    top_n = int(data.get("top_n", 5))
    model = model_data["model"]
    recs = model.recommend(user_id, top_n)
    return jsonify({"recommendations": recs})


@app.route("/evaluate", methods=["POST"])
def evaluate():
    from sklearn.model_selection import train_test_split
    from src.loader import load_data
    df, R_full, mask, U_true, V_true, n_users, n_items = load_data(seed=42)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    rmse = model_data["model"].get_rmse(test_df, mask, R_full)
    return jsonify({"model": "svd", "rmse": round(rmse, 4)})


if __name__ == "__main__":
    load_models()
    print("Starting Collaborative Filtering Recommendation API on port 6033...")
    app.run(host="0.0.0.0", port=6033, debug=False)
