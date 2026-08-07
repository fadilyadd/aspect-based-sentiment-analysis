# Portfolio Risk Prediction

ML binary classification project predicting portfolio risk alerts.

## Quick Start

```bash
pip install -r requirements.txt
python train.py      # train models
python demo.py        # run demo
python server.py      # start API server (port 6025)
```

## API

```
GET  /health
POST /predict  {"stock1_return":0.02,"stock2_return":-0.01,"stock3_return":0.03,"portfolio_value":100000,"beta":1.2,"sharpe_ratio":1.5,"volatility":0.15}
```

## Models: LogisticRegression, RandomForestClassifier

## Metrics: F1, ROC-AUC
