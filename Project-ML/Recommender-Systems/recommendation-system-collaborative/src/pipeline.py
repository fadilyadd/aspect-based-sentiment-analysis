"""Training pipeline for collaborative filtering recommendation."""
import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split

from src.loader import load_data
from src.models import SVDRecommender


def train():
    df, R_full, mask, U_true, V_true, n_users, n_items = load_data(seed=42)

    model = SVDRecommender(n_factors=10)
    model.fit(df, R_full, n_users, n_items)

    # Evaluate on a held-out portion
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    rmse = model.get_rmse(test_df, mask, R_full)

    print("=== SVD Recommender ===")
    print(f"  Users: {n_users}, Items: {n_items}")
    print(f"  RMSE:   {rmse:.4f}")

    out = "models"
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/svd_model.pkl", "wb") as f:
        pickle.dump({
            "model": model,
            "n_users": n_users,
            "n_items": n_items,
        }, f)

    print(f"\nModel saved to {out}/")
    return model


if __name__ == "__main__":
    train()
