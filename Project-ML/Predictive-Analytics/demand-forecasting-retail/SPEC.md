# Demand Forecasting for Retail — Specification

## Project Overview
Regression project to forecast retail sales based on store and temporal features.

## Data
- **Samples**: 500 synthetic retail records
- **Features**: store_id, day_of_week, month, is_holiday, promotion, competitor_price
- **Target**: sales (continuous)
- **Seed**: 42

## Models
1. **Linear Regression** — interpretable baseline
2. **Random Forest Regressor** (n_estimators=100) — higher accuracy

## Metrics
- Mean Absolute Error (MAE)
- Mean Absolute Percentage Error (MAPE)

## Output
- `models/linear_regression_model.pkl`
- `models/random_forest_model.pkl`

## API (port 6034)
- `GET /health` → `{"status": "ok"}`
- `POST /predict` → `{"predicted_sales": float, "model": str}`
- `POST /evaluate` → full metrics

## Demo
`python demo.py` — runs 5 test predictions
