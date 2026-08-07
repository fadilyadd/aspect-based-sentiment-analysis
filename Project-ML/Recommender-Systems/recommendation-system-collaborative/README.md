# Collaborative Filtering Recommendation System

Recommendation system using matrix factorization (SVD) to predict missing user-item ratings.

## Quick Start

```bash
pip install -r requirements.txt
python train.py      # Train model and save to models/
python server.py     # Start API server on port 6033
python demo.py       # Run demo predictions
```

## API

```
POST /predict
Body: {"user_id": 1, "item_id": 5}
Response: {"predicted_rating": 4.2, "model": "svd"}

POST /recommend
Body: {"user_id": 1, "top_n": 5}
Response: {"recommendations": [{"item_id": 3, "predicted_rating": 4.8}, ...]}
```

```
GET /health
Response: {"status": "ok"}
```

## Models

- `models/svd_model.pkl` — SVD matrix factorization

## Metrics

- Root Mean Squared Error (RMSE)
