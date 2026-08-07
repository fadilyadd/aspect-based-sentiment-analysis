# SPEC.md — Portfolio Risk Prediction

## 1. Project Overview
- **Name**: Portfolio Risk Prediction
- **Type**: Binary Classification ML fullstack project
- **Summary**: Predicts portfolio risk alerts (high/low) using LogisticRegression and RandomForest.
- **Target Users**: Portfolio managers, risk analysts

## 2. Data
- 1000 synthetic samples, seed=42
- Features: stock1_return, stock2_return, stock3_return, portfolio_value, beta, sharpe_ratio, volatility
- Target: risk_alert (high/low)

## 3. ML Pipeline
- Models: LogisticRegression, RandomForestClassifier
- Metrics: F1, ROC-AUC
- Train/test split: 80/20
- Preprocessing: StandardScaler

## 4. API
- Port: 6025
- POST /predict — JSON input → predicted risk alert
- GET /health — health check

## 5. Files
- demo.py, server.py, train.py
- src/{__init__,loader,models,pipeline}.py
- models/ (trained artifacts)
- README.md, requirements.txt, LICENSE, .gitignore, SPEC.md
