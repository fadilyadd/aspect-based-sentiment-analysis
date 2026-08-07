# Student Performance Prediction

Binary classification: predict whether a student will pass based on study habits and background features.

## Quick Start

```bash
pip install -r requirements.txt
python train.py      # Train models and save to models/
python server.py     # Start API server on port 6035
python demo.py       # Run demo predictions
```

## API

```
POST /predict
Body: {"study_hours": 6.5, "sleep_hours": 7.0, "attendance": 85.0, "previous_grades": 75.0, "parental_education": 2, "internet_access": 1, "extracurricular": 0}
Response: {"prediction": "pass", "probability": 0.82, "model": "random_forest"}
```

```
GET /health
Response: {"status": "ok"}
```

## Models

- `models/decision_tree_model.pkl`
- `models/random_forest_model.pkl`

## Metrics

- Accuracy
- F1 Score
