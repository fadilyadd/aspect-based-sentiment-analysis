"""Pipeline for music recommendation engine."""
import os
from src.loader import load_data
from src.models import MusicRecommender
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class Pipeline:
    """End-to-end pipeline for music recommendation."""

    def __init__(self, data_dir: str = "data", models_dir: str = "models",
                 n_users: int = 1000, n_songs: int = 5000, n_interactions: int = 50000):
        self.data_dir = data_dir
        self.models_dir = models_dir
        self.n_users = n_users
        self.n_songs = n_songs
        self.n_interactions = n_interactions
        self.model = MusicRecommender(model_dir=models_dir)
        self.data = None
        self.metrics = {}

    def run(self):
        """Run the full pipeline: load data, train, evaluate."""
        # Load data
        self.data = load_data(
            data_dir=self.data_dir,
            n_users=self.n_users,
            n_songs=self.n_songs,
            n_interactions=self.n_interactions,
        )

        # Train
        print("\nTraining music recommendation models...")
        self.model.train(self.data)

        # Evaluate: compute coverage and recommendation diversity
        print("\nEvaluating recommendations...")
        metrics = self._evaluate()
        self.metrics = metrics

        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

        # Save
        self.model.save()

        return metrics

    def _evaluate(self):
        """Evaluate recommendation quality."""
        df = self.data["df"]

        # Train/test split on interactions per user
        from sklearn.model_selection import train_test_split

        # Hold out 20% of each user's interactions for evaluation
        test_users = np.random.RandomState(42).choice(
            df["user_id"].unique(), size=min(500, df["user_id"].nunique()), replace=False
        )

        hit_count = 0
        total_recommendations = 0

        for user_id in test_users:
            user_data = df[df["user_id"] == user_id]
            if len(user_data) < 3:
                continue

            held_out = user_data.sample(frac=0.2, random_state=42)
            train_songs = set(user_data.drop(held_out.index)["song_id"].values)
            held_out_songs = set(held_out["song_id"].values)

            # Get recommendations
            recs = self.model.recommend_for_user(user_id, n_recommendations=10)
            rec_songs = {r["song_id"] for r in recs}

            # Hit rate: did we recommend any held-out song?
            hits = len(rec_songs & held_out_songs)
            hit_count += min(hits, 1)
            total_recommendations += 1

        hit_rate = hit_count / max(total_recommendations, 1)

        # Coverage: how many unique songs are ever recommended across all test users?
        all_rec_songs = set()
        for user_id in test_users:
            recs = self.model.recommend_for_user(user_id, n_recommendations=10)
            all_rec_songs.update(r["song_id"] for r in recs)

        catalog_coverage = len(all_rec_songs) / max(len(self.data["song_ids"]), 1)

        return {
            "hit_rate_at_10": float(hit_rate),
            "catalog_coverage": float(catalog_coverage),
            "num_test_users": int(total_recommendations),
            "unique_songs_recommended": int(len(all_rec_songs)),
        }
