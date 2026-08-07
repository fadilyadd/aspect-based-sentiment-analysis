"""Training script for music recommendation engine."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.loader import load_data
from src.models import MusicRecommender
from sklearn.model_selection import train_test_split
import numpy as np


def main():
    print("=" * 60)
    print("Music Recommendation Engine — Model Training")
    print("=" * 60)

    # Load data
    data = load_data(
        data_dir="data",
        n_users=1000,
        n_songs=5000,
        n_interactions=50000,
    )
    print(f"Loaded {data['df'].shape[0]} interactions, "
          f"{len(data['user_ids'])} users, {len(data['song_ids'])} songs")

    # Train
    model = MusicRecommender(model_dir="models")
    model.train(data)

    # Quick eval: similar songs quality
    print("\nSample similar songs (song_idx=0):")
    similar = model.similar_songs(0, n=5)
    for s in similar:
        print(f"  song_id={s['song_id']}, score={s['similarity_score']:.4f}")

    print("\nSample recommendations for user_0:")
    recs = model.recommend_for_user("user_0", n_recommendations=5)
    for r in recs:
        print(f"  song_id={r['song_id']}, score={r['similarity_score']:.4f}")

    # Save
    model.save()

    print("\nTraining complete!")
    return model


if __name__ == "__main__":
    main()
