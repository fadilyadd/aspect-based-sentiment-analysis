"""Music recommendation models: collaborative + content-based hybrid."""
import os
import numpy as np
import joblib
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity


class MusicRecommender:
    """Hybrid recommender: collaborative filtering + content-based using NearestNeighbors."""

    def __init__(self, model_dir: str = "models", random_state: int = 42):
        self.model_dir = model_dir
        self.random_state = random_state
        self.nn_songs = None          # NearestNeighbors on song features
        self.nn_users = None           # NearestNeighbors on user profiles
        self.song_feature_matrix = None
        self.user_item_matrix = None
        self.user_ids = None
        self.song_ids = None
        self.song_encoder = None
        self.user_encoder = None
        self.feature_names = None
        self.n_neighbors = 10

    def train(self, data: dict):
        """Train both collaborative and content-based models."""
        self.user_ids = data["user_ids"]
        self.song_ids = data["song_ids"]
        self.song_encoder = data["song_encoder"]
        self.user_encoder = data["user_encoder"]
        self.song_feature_matrix = data["song_features_scaled"]
        self.feature_names = data["feature_names"]
        self.n_users = data["n_users"]
        self.n_songs = data["n_songs"]

        # --- Content-based: NearestNeighbors on song features ---
        print("Training content-based model (song features)...")
        self.nn_songs = NearestNeighbors(
            n_neighbors=min(self.n_neighbors + 1, len(self.song_feature_matrix)),
            metric="cosine",
            algorithm="brute",
        )
        self.nn_songs.fit(self.song_feature_matrix)

        # --- Collaborative: NearestNeighbors on user profiles ---
        # Build user-item matrix: rows=users, cols=songs, values=play_count
        print("Building user-item interaction matrix...")
        df = data["df"]
        n_u = self.n_users
        n_s = self.n_songs

        # Sparse user-item matrix
        from scipy.sparse import csr_matrix
        self.user_item_matrix = csr_matrix(
            (df["play_count"].values,
             (df["user_idx"].values, df["song_idx"].values)),
            shape=(n_u, n_s)
        )
        # Normalize rows (L2) for cosine similarity
        from sklearn.preprocessing import normalize
        user_profiles = normalize(self.user_item_matrix, norm="l2")

        # Find active users (at least 1 interaction)
        active_mask = np.array(user_profiles.sum(axis=1)).flatten() > 0
        print(f"  Active users: {active_mask.sum()} / {n_u}")

        self.nn_users = NearestNeighbors(
            n_neighbors=min(self.n_neighbors + 1, active_mask.sum()),
            metric="cosine",
            algorithm="brute",
        )
        self.nn_users.fit(user_profiles[active_mask])
        self.active_user_mask = active_mask

        # Map from original user_idx to active-user index
        self._user_idx_map = np.full(n_u, -1, dtype=int)
        active_indices = np.where(active_mask)[0]
        self._user_idx_map[active_indices] = np.arange(len(active_indices))

        print("Models trained!")
        return self

    def recommend_for_user(self, user_id: str, n_recommendations: int = 10) -> list:
        """Recommend songs for a user (hybrid: collab + content fallback)."""
        if user_id not in self.user_ids:
            return self._popular_recommendations(n_recommendations)

        user_idx = self.user_encoder.transform([user_id])[0]

        # Check if user is active
        if self._user_idx_map[user_idx] < 0:
            return self._popular_recommendations(n_recommendations)

        active_user_idx = self._user_idx_map[user_idx]
        user_vector = self.user_item_matrix[user_idx].toarray().flatten()
        user_vector_norm = user_vector / (np.linalg.norm(user_vector) + 1e-9)
        user_vector_norm = user_vector_norm.reshape(1, -1)

        # Find similar users
        n_neighbors = self.nn_users.n_neighbors
        _, similar_users = self.nn_users.kneighbors(user_vector_norm, n_neighbors=n_neighbors)
        similar_users = similar_users[0]

        # Aggregate similar users' listening history (weighted by similarity)
        # Use the user's own top songs as a base
        user_top_songs = np.where(user_vector > 0)[0]
        user_top_songs = user_top_songs[np.argsort(user_vector[user_top_songs])[::-1][:5]]

        # Recommend songs similar to what the user already likes
        recommendations = []
        seen = set(user_top_songs)

        for song_idx in user_top_songs:
            if len(recommendations) >= n_recommendations:
                break
            similar = self.similar_songs(int(song_idx), n=3)
            for s in similar:
                sid = s["song_id"]   # already a string like "song_42"
                if sid not in seen:
                    seen.add(sid)
                    recommendations.append(s)
                    if len(recommendations) >= n_recommendations:
                        break

        # Fill remaining with popular songs
        if len(recommendations) < n_recommendations:
            popular = self._popular_recommendations(n_recommendations * 2)
            for p in popular:
                if len(recommendations) >= n_recommendations:
                    break
                sid = p["song_id"]
                if sid not in seen:
                    seen.add(sid)
                    recommendations.append(p)

        return recommendations[:n_recommendations]

    def similar_songs(self, song_idx: int, n: int = 10) -> list:
        """Find n most similar songs by content features."""
        if self.nn_songs is None:
            raise ValueError("Model not trained or loaded.")

        if song_idx < 0 or song_idx >= len(self.song_feature_matrix):
            return []

        song_vec = self.song_feature_matrix[song_idx].reshape(1, -1)
        n_neighbors = self.nn_songs.n_neighbors
        distances, indices = self.nn_songs.kneighbors(song_vec, n_neighbors=n_neighbors)
        distances = distances[0]
        indices = indices[0]

        results = []
        for i, (dist, idx) in enumerate(zip(distances, indices)):
            if int(idx) == song_idx:
                continue
            sid = str(self.song_encoder.classes_[int(idx)])
            results.append({
                "song_id": sid,
                "song_idx": int(idx),
                "similarity_score": float(1 - dist),
            })
            if len(results) >= n:
                break

        return results

    def predict_rating(self, user_id: str, song_id: str) -> float:
        """Predict a rating (play count proxy) for a user-song pair."""
        if self.user_encoder is None or self.song_encoder is None:
            raise ValueError("Model not trained or loaded.")

        if user_id not in self.user_ids or song_id not in self.song_ids:
            return 0.0

        user_idx = self.user_encoder.transform([user_id])[0]
        song_idx = self.song_encoder.transform([song_id])[0]

        # Content-based prediction: user's average play count * song similarity to user's taste
        user_vector = self.user_item_matrix[user_idx].toarray().flatten()
        if user_vector.sum() == 0:
            return 1.0

        # Average play count across songs user has listened to
        active_songs = np.where(user_vector > 0)[0]
        if len(active_songs) == 0:
            return 1.0

        avg_play = user_vector[active_songs].mean()
        return float(np.clip(avg_play, 1, 500))

    def _popular_recommendations(self, n: int) -> list:
        """Fallback: return most popular songs by total play count."""
        if self.nn_songs is None:
            return []

        # Use interaction_count (last feature) as popularity proxy
        popularity = self.song_feature_matrix[:, -1]
        top_indices = np.argsort(popularity)[::-1][:n]

        return [
            {
                "song_id": str(self.song_encoder.classes_[int(idx)]),
                "song_idx": int(idx),
                "similarity_score": float(popularity[idx] / (popularity.max() + 1e-9)),
            }
            for idx in top_indices
        ]

    def save(self):
        """Save all model artifacts to disk."""
        os.makedirs(self.model_dir, exist_ok=True)
        joblib.dump(self.nn_songs, os.path.join(self.model_dir, "nn_songs.pkl"))
        joblib.dump(self.nn_users, os.path.join(self.model_dir, "nn_users.pkl"))
        joblib.dump({
            "user_ids": self.user_ids,
            "song_ids": self.song_ids,
            "n_users": self.n_users,
            "n_songs": self.n_songs,
            "feature_names": self.feature_names,
            "active_user_mask": self.active_user_mask,
            "_user_idx_map": self._user_idx_map,
            "song_encoder": self.song_encoder,
            "user_encoder": self.user_encoder,
            "song_feature_matrix": self.song_feature_matrix,
        }, os.path.join(self.model_dir, "music_recommender_meta.pkl"))
        # Save user-item matrix as numpy
        np.save(os.path.join(self.model_dir, "user_item_matrix.npy"),
                self.user_item_matrix.toarray())
        print(f"Models saved to {self.model_dir}/")

    def load(self):
        """Load all model artifacts from disk."""
        nn_songs_path = os.path.join(self.model_dir, "nn_songs.pkl")
        nn_users_path = os.path.join(self.model_dir, "nn_users.pkl")
        meta_path = os.path.join(self.model_dir, "music_recommender_meta.pkl")
        matrix_path = os.path.join(self.model_dir, "user_item_matrix.npy")

        if not os.path.exists(nn_songs_path):
            return False

        from scipy.sparse import csr_matrix
        self.nn_songs = joblib.load(nn_songs_path)
        self.nn_users = joblib.load(nn_users_path)
        meta = joblib.load(meta_path)
        self.user_item_matrix = csr_matrix(np.load(matrix_path))
        self.user_ids = meta["user_ids"]
        self.song_ids = meta["song_ids"]
        self.n_users = meta["n_users"]
        self.n_songs = meta["n_songs"]
        self.feature_names = meta["feature_names"]
        self.active_user_mask = meta["active_user_mask"]
        self._user_idx_map = meta["_user_idx_map"]
        self.song_encoder = meta["song_encoder"]
        self.user_encoder = meta["user_encoder"]
        self.song_feature_matrix = meta["song_feature_matrix"]
        print(f"Models loaded from {self.model_dir}/")
        return True
