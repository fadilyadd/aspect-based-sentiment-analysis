# Project: Energy Efficiency in Buildings
## Type: Multi-Output Regression
## Description
Predicts heating and cooling loads for buildings based on physical attributes.
## Features
- relative_compactness, surface_area, wall_area, roof_area, overall_height, orientation, glazing_area, glazing_area_distribution
## Models
- RandomForestRegressor
## Metrics
- R² Score
## Data
- Synthetic: 500 samples, seed=42
## API
- POST /predict — JSON input → heating_load, cooling_load
- GET /health — health check
## Port
- 6015
