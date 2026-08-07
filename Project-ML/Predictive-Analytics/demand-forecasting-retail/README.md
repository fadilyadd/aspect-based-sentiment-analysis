# Demand Forecasting for Retail

Regression project to forecast retail sales using store and temporal features.

## Quick Start

```bash
pip install -r requirements.txt
python train.py      # Train models and save to models/
python server.py     # Start API server on port 6034
python demo.py       # Run demo predictions
```

## API

```
POST /predict
Body: {"store_id": 1, "day_of_week": 3, "month": 7, "is_holiday": 0, "promotion": 1, "competitor_price": 12.5}
Response: {"predicted_sales": 1250.5, "model": "random_forest"}
```

```
GET /health
Response: {"status": "ok"}
```

## Models

- `models/linear_regression_model.pkl`
- `models/random_forest_model.pkl`

## Metrics

- Mean Absolute Error (MAE)
- Mean Absolute Percentage Error (MAPE)
