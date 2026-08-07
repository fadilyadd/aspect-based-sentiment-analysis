# Collaborative Filtering Recommendation System — Specification

## Project Overview
Recommendation system using matrix factorization (SVD) to predict missing user-item ratings from a sparse rating matrix.

## Data
- **Users**: 100 synthetic users
- **Items**: 100 synthetic items
- **Ratings**: 1-5 scale, sparse matrix
- **Seed**: 42

## Models
- **SVD Matrix Factorization** (scipy.linalg.svd or TruncatedSVD)
  - Reconstruct full rating matrix from low-rank approximation
  - Predict missing ratings via dot product of user/item latent factors

## Metrics
- Root Mean Squared Error (RMSE)

## Output
- `models/svd_model.pkl`

## API (port 6033)
- `GET /health` → `{"status": "ok"}`
- `POST /predict` → `{"predicted_rating": float, "model": "svd"}`
- `POST /recommend` → `{"recommendations": [...]}`
- `POST /evaluate` → full metrics

## Demo
`python demo.py` — runs test predictions
