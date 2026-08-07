# Image Quality Assessment — Specification

## Project Overview
Regression project to predict image quality score (0-100) from synthetic image features.

## Data
- **Samples**: 500 synthetic images
- **Features**: sharpness, contrast, brightness, colorfulness, noise_level, resolution
- **Target**: quality_score (0-100, continuous)
- **Seed**: 42

## Models
- **Random Forest Regressor** (n_estimators=100)

## Metrics
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

## Output
- `models/random_forest_model.pkl`

## API (port 6032)
- `GET /health` → `{"status": "ok"}`
- `POST /predict` → `{"quality_score": float, "model": str}`
- `POST /evaluate` → full metrics

## Demo
`python demo.py` — runs 5 test predictions
