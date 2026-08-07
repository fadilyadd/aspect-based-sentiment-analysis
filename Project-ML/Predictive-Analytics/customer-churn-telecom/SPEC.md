# Project: Customer Churn Prediction (Telecom)
## Type: Binary Classification
## Description
Predicts customer churn for a telecom provider.
## Features
- tenure, monthly_charges, total_charges, contract_type, paperless_billing, tech_support, online_security, payment_method
## Models
- GradientBoostingClassifier
## Metrics
- ROC-AUC, Confusion Matrix
## Data
- Synthetic: 1000 samples, seed=42
## API
- POST /predict — JSON input → churn yes/no
- GET /health — health check
## Port
- 6014
