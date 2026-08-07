# SPEC.md — Car Price Prediction

## 1. Project Overview
- **Name**: Car Price Prediction
- **Type**: Regression ML fullstack project
- **Summary**: Predicts car prices based on vehicle features using RandomForestRegressor.
- **Target Users**: Automotive analysts, dealers

## 2. Data
- 500 synthetic samples, seed=42
- Features: year, mileage, engine_size, horsepower, fuel_type, gearbox, brand
- Target: price

## 3. ML Pipeline
- Models: RandomForestRegressor
- Metrics: MAE
- Train/test split: 80/20
- Preprocessing: StandardScaler, OneHotEncoder for categorical

## 4. API
- Port: 6022
- POST /predict — JSON input → predicted price
- GET /health — health check

## 5. Files
- demo.py, server.py, train.py
- src/{__init__,loader,models,pipeline}.py
- models/ (trained artifacts)
- README.md, requirements.txt, LICENSE, .gitignore, SPEC.md
