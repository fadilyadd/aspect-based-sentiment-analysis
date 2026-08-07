# Insurance Premium Prediction

ML regression project predicting insurance charges from applicant features.

## Quick Start

```bash
pip install -r requirements.txt
python train.py      # train models
python demo.py        # run demo
python server.py      # start API server (port 6021)
```

## API

```
GET  /health
POST /predict  {"age":25,"sex":"male","bmi":22.0,"children":0,"smoker":"yes","region":"northeast"}
```

## Models
- LinearRegression
- Ridge Regression

## Metrics: MAE, RMSE, R²
