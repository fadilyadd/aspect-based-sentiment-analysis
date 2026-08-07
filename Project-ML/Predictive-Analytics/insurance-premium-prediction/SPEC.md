# SPEC.md — Insurance Premium Prediction

## 1. Project Overview
- **Name**: Insurance Premium Prediction
- **Type**: Regression ML fullstack project
- **Summary**: Predicts insurance charges based on applicant features using LinearRegression and Ridge regression.
- **Target Users**: Insurance analysts, data scientists

## 2. Data
- 1000 synthetic samples, seed=42
- Features: age, sex, bmi, children, smoker, region
- Target: charges

## 3. ML Pipeline
- Models: LinearRegression, Ridge
- Metrics: MAE, RMSE, R²
- Train/test split: 80/20
- Preprocessing: StandardScaler, OneHotEncoder for categorical

## 4. API
- Port: 6021
- POST /predict — JSON input → predicted charges
- GET /health — health check

## 5. Files
- demo.py, server.py, train.py
- src/{__init__,loader,models,pipeline}.py
- models/ (trained artifacts)
- README.md, requirements.txt, LICENSE, .gitignore, SPEC.md
