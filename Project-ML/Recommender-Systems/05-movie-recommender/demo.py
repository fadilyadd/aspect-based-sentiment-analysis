"""
demo.py — Movie Recommender (Hybrid SVD + Content-Based)
Port: 5016
Run: python demo.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import joblib
import pandas as pd
import numpy as np

MODEL_DIR = Path(__file__).parent / "models"
DATA_DIR = Path(__file__).parent / "data" / "raw"

def main():
    svd = joblib.load(MODEL_DIR / "svd_model.pkl")
    movie_index = joblib.load(MODEL_DIR / "movie_index.pkl")
    ratings = pd.read_csv(DATA_DIR / "ratings.csv")

    # Recommend for user 1
    sys.path.insert(0, str(Path(__file__).parent))
    from app import hybrid_recommend

    recs = hybrid_recommend(user_id=1, ratings_df=ratings,
                            movie_index=movie_index,
                            movie_id_to_idx=joblib.load(MODEL_DIR / "movie_id_to_idx.pkl"),
                            genre_matrix=joblib.load(MODEL_DIR / "genre_matrix.pkl"),
                            svd_model=svd, top_k=5)
    print("Top 5 recommendations for user 1:")
    for _, r in recs.iterrows():
        print(f"  [{r['title'][:50]:50s}] score={r['hybrid_score']:.4f}")

if __name__ == "__main__":
    main()
