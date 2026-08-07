# Electricity Price Forecasting

ML-powered electricity price forecasting using temporal and environmental features.

## Quick Start

```bash
pip install -r requirements.txt
python train.py     # Train and save models
python demo.py      # Test predictions
python server.py    # Start API server on port 6012
```

## API

```bash
curl -X POST http://localhost:6012/predict \
  -H "Content-Type: application/json" \
  -d '{"hour":14,"day_of_week":3,"month":6,"temperature":28,"humidity":65,"demand":4500}'
```

## Models
- LinearRegression
- RandomForestRegressor
