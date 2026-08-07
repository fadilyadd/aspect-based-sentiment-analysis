# Real Estate Price Prediction - ML Fullstack Project

## Overview
Regression ML project that predicts real estate property prices based on property features.
Uses LightGBM regression to predict property market value.

## Features
- `area_sqft` - Total living area (sq ft)
- `bedrooms` - Number of bedrooms
- `bathrooms` - Number of bathrooms
- `location_score` - Neighborhood score (1-10)
- `age_years` - Age of property (years)
- `garage_spaces` - Number of garage parking spaces
- `pool` - Has pool (0/1)
- `basement` - Has basement (0/1)
- `year_built` - Year built
- `lot_size` - Lot size (acres)
- `stories` - Number of stories
- `heating_type` - Heating type (0-2: gas, electric, heat pump)
- `cooling_type` - Cooling type (0-2: central, window, none)

## Model
- **Algorithm**: LightGBM (Regression)
- **Target**: price (USD)
- **Training**: Train/test split

## Quick Start

### Installation
```bash
pip install -r requirements.txt
```

### Training
```bash
python train.py
```

### Run Server
```bash
python server.py
```
API available at `http://localhost:5025`

### Run Demo
```bash
python demo.py
```

## API Endpoints

### GET /health
Health check endpoint.
```json
{"status": "healthy"}
```

### POST /predict
Make a prediction.
```json
{
  "features": {
    "area_sqft": 2500, "bedrooms": 4, "bathrooms": 3,
    "location_score": 8.5, "age_years": 5, "garage_spaces": 2,
    "pool": 1, "basement": 1, "year_built": 2019,
    "lot_size": 0.35, "stories": 2, "heating_type": 0,
    "cooling_type": 0
  }
}
```

## Results
- R² Score: ~85-92%
- MAE: ~$15,000-25,000
- RMSE: ~$20,000-35,000
- Training samples: ~5,000
- Features: 13

## Project Structure
```
real-estate-price-prediction/
├── server.py
├── train.py
├── demo.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── loader.py
│   ├── models.py
│   └── pipeline.py
└── data/
    └── dataset.csv
└── models/
    └── real_estate_price.pkl
```

## Dataset
Synthetic dataset modeled on real estate market data with realistic price distributions.
