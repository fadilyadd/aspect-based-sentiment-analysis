# Car Price Prediction

ML regression project predicting car prices from vehicle features.

## Quick Start

```bash
pip install -r requirements.txt
python train.py      # train models
python demo.py        # run demo
python server.py      # start API server (port 6022)
```

## API

```
GET  /health
POST /predict  {"year":2020,"mileage":30000,"engine_size":2.0,"horsepower":150,"fuel_type":"petrol","gearbox":"automatic","brand":"toyota"}
```

## Model: RandomForestRegressor

## Metric: MAE
