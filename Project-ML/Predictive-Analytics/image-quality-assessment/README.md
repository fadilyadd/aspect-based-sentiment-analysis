# Image Quality Assessment

Regression: predict image quality score (0-100) from image features using Random Forest Regressor.

## Quick Start

```bash
pip install -r requirements.txt
python train.py      # Train model and save to models/
python server.py     # Start API server on port 6032
python demo.py       # Run demo predictions
```

## API

```
POST /predict
Body: {"sharpness": 85.5, "contrast": 70.2, "brightness": 60.0, "colorfulness": 55.0, "noise_level": 5.0, "resolution": 1920}
Response: {"quality_score": 72.3, "model": "random_forest"}
```

```
GET /health
Response: {"status": "ok"}
```

## Models

- `models/random_forest_model.pkl` — Random Forest Regressor

## Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
