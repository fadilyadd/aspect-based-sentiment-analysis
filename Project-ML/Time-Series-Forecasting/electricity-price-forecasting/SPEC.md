# Project: Electricity Price Forecasting
## Type: Regression
## Description
Forecasts electricity prices based on temporal and environmental factors.
## Features
- Hour, day_of_week, month, temperature, humidity, demand
## Models
- LinearRegression
- RandomForestRegressor
## Metrics
- MAE, RMSE
## Data
- Synthetic: 500 samples, seed=42
## API
- POST /predict — JSON input → price forecast
- GET /health — health check
## Port
- 6012
