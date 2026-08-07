#!/usr/bin/env python3
"""Demo: run collaborative filtering predictions (no server needed)."""
import pickle
import os

def main():
    if not os.path.exists("models/svd_model.pkl"):
        print("Model not found, running train.py first...")
        from src.pipeline import train
        train()

    with open("models/svd_model.pkl", "rb") as f:
        data = pickle.load(f)

    model = data["model"]

    print("\n=== Collaborative Filtering Demo ===\n")

    # Test predictions
    test_pairs = [(0, 5), (1, 10), (5, 25), (10, 0), (50, 50)]
    for u, i in test_pairs:
        rating = model.predict(u, i)
        print(f"  User {u} → Item {i}: predicted rating = {rating:.2f}")

    print()
    # Test recommendations
    for user_id in [0, 5, 10]:
        recs = model.recommend(user_id, top_n=3)
        print(f"  User {user_id} top-3 recommendations: {recs}")
    print("\nAll demos passed.")


if __name__ == "__main__":
    main()
