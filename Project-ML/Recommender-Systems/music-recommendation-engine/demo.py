"""Demo script for music recommendation engine."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import Pipeline


def main():
    print("=" * 60)
    print("Music Recommendation Engine — Demo")
    print("=" * 60)

    pipeline = Pipeline(
        data_dir="data",
        models_dir="models",
        n_users=1000,
        n_songs=5000,
        n_interactions=50000,
    )
    metrics = pipeline.run()

    # Load model for inference demo
    from src.models import MusicRecommender
    model = MusicRecommender(model_dir="models")
    model.load()

    print("\n" + "=" * 60)
    print("Similar Songs (for song_0)")
    print("=" * 60)
    similar = model.similar_songs(0, n=5)
    for s in similar:
        print(f"  song_id={s['song_id']:<12} similarity={s['similarity_score']:.4f}")

    print("\n" + "=" * 60)
    print("Recommendations for user_0")
    print("=" * 60)
    recs = model.recommend_for_user("user_0", n_recommendations=5)
    for r in recs:
        print(f"  song_id={r['song_id']:<12} score={r['similarity_score']:.4f}")

    print("\n" + "=" * 60)
    print("Recommendation Metrics")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    print("\nDemo complete!")


if __name__ == "__main__":
    main()
