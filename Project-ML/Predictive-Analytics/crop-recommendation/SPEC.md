# Project: Crop Recommendation System
## Type: Multiclass Classification
## Description
Recommends optimal crop types based on soil and environmental features using machine learning.
## Features
- N, P, K (nitrogen, phosphorus, potassium) levels
- Temperature, Humidity, pH, Rainfall
## Models
- DecisionTreeClassifier
- RandomForestClassifier
## Metrics
- Classification Report (precision, recall, F1)
## Data
- Synthetic: 1000 samples, seed=42
- Real: YBI Foundation Crop Recommendation dataset
## API
- POST /predict — JSON input → crop prediction
- GET /health — health check
## Port
- 6011
