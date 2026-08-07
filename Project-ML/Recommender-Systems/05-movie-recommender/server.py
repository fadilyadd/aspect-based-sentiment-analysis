"""
server.py — Movie Recommender (Hybrid SVD + Content-Based)
Port: 5016
Run: python server.py
"""
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

app = Flask(__name__)

MODEL_DIR = Path(__file__).parent / "models"
DATA_DIR = Path(__file__).parent / "data" / "raw"

svd = joblib.load(MODEL_DIR / "svd_model.pkl")
movie_index = joblib.load(MODEL_DIR / "movie_index.pkl")
movie_id_to_idx = joblib.load(MODEL_DIR / "movie_id_to_idx.pkl")
genre_matrix = joblib.load(MODEL_DIR / "genre_matrix.pkl")
ratings = pd.read_csv(DATA_DIR / "ratings.csv")
genre_dense = genre_matrix.toarray()


def get_svd_prediction(user_id, movie_id):
    return svd.predict(user_id, movie_id).est


def get_similar_movies(movie_id, top_n=10):
    if movie_id not in movie_id_to_idx:
        return []
    idx = movie_id_to_idx[movie_id]
    movie_vec = genre_dense[idx]
    sim_scores = cosine_similarity(movie_vec.reshape(1, -1), genre_dense).flatten()
    sim_indices = sim_scores.argsort()[::-1][1:top_n + 1]
    results = []
    for i in sim_indices:
        row = movie_index.iloc[i]
        results.append({
            "movieId": int(row["movieId"]),
            "title": row["title"],
            "genres": row.get("genres", ""),
            "year": row.get("year", ""),
            "similarity": float(sim_scores[i])
        })
    return results


def hybrid_recommend(user_id, top_k=10, alpha=0.7):
    rated = set(ratings[ratings["userId"] == user_id]["movieId"].values)
    all_movies = movie_index["movieId"].values
    user_ratings = ratings[ratings["userId"] == user_id]
    liked = user_ratings[user_ratings["rating"] >= 4.0]
    if liked.empty:
        liked = user_ratings.nlargest(10, "rating")
    if liked.empty:
        return []

    profile_vecs = []
    for mid in liked["movieId"].values[:50]:
        if mid in movie_id_to_idx:
            profile_vecs.append(genre_dense[movie_id_to_idx[mid]])
    if not profile_vecs:
        return []
    user_profile = np.mean(profile_vecs, axis=0)

    results = []
    for mid in all_movies:
        if mid in rated:
            continue
        svd_score = get_svd_prediction(user_id, mid)
        if mid in movie_id_to_idx:
            idx = movie_id_to_idx[mid]
            movie_vec = genre_dense[idx]
            dot = float(np.dot(user_profile, movie_vec))
            norm_p = float(np.linalg.norm(user_profile))
            norm_m = float(np.linalg.norm(movie_vec))
            content_score = dot / (norm_p * norm_m + 1e-9)
        else:
            content_score = 0.0
        svd_norm = (svd_score - 0.5) / 4.5
        hybrid_score = alpha * svd_norm + (1 - alpha) * content_score
        results.append({
            "movieId": int(mid),
            "svd_score": float(svd_score),
            "content_score": float(content_score),
            "hybrid_score": float(hybrid_score),
        })

    results.sort(key=lambda x: -x["hybrid_score"])
    top = results[:top_k]
    movie_ids = [r["movieId"] for r in top]
    titles = movie_index[movie_index["movieId"].isin(movie_ids)][["movieId", "title", "genres", "year"]]
    titles_dict = {int(r.movieId): {"title": r.title, "genres": r.get("genres", ""), "year": r.get("year", "")} for _, r in titles.iterrows()}
    for r in top:
        t = titles_dict.get(r["movieId"], {})
        r["title"] = t.get("title", "")
        r["genres"] = t.get("genres", "")
        r["year"] = t.get("year", "")
    return top


@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json()
    user_id = int(data.get("user_id", 1))
    top_k = int(data.get("top_k", 10))
    alpha = float(data.get("alpha", 0.7))
    recs = hybrid_recommend(user_id, top_k=top_k, alpha=alpha)
    return jsonify(recs)


@app.route("/similar", methods=["GET"])
def similar():
    movie_id = int(request.args.get("movie_id", 1))
    top_n = int(request.args.get("top_n", 10))
    recs = get_similar_movies(movie_id, top_n=top_n)
    return jsonify(recs)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    user_id = int(data.get("user_id", 1))
    movie_id = int(data.get("movie_id", 1))
    score = get_svd_prediction(user_id, movie_id)
    return jsonify({"user_id": user_id, "movie_id": movie_id, "predicted_rating": round(score, 4)})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5016, debug=False)
