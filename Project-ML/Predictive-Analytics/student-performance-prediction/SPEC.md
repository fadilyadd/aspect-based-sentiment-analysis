# Student Performance Prediction — Specification

## Project Overview
Binary classification project to predict student pass/fail outcomes based on study habits and background features.

## Data
- **Samples**: 500 synthetic student records
- **Features**: study_hours, sleep_hours, attendance, previous_grades, parental_education, internet_access, extracurricular
- **Target**: pass (0 = fail, 1 = pass)
- **Seed**: 42

## Models
1. **Decision Tree** — interpretable baseline
2. **Random Forest Classifier** (n_estimators=100) — higher accuracy

## Metrics
- Accuracy
- F1 Score

## Output
- `models/decision_tree_model.pkl`
- `models/random_forest_model.pkl`

## API (port 6035)
- `GET /health` → `{"status": "ok"}`
- `POST /predict` → `{"prediction": "pass|fail", "probability": float, "model": str}`
- `POST /evaluate` → full metrics

## Demo
`python demo.py` — runs 5 test predictions
