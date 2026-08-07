# Customer Churn Prediction (Telecom)

ML-powered customer churn prediction for telecom services.

## Quick Start

```bash
pip install -r requirements.txt
python train.py     # Train and save models
python demo.py      # Test predictions
python server.py    # Start API server on port 6014
```

## API

```bash
curl -X POST http://localhost:6014/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure":12,"monthly_charges":70.5,"total_charges":846,"contract_type":1,"paperless_billing":1,"tech_support":0,"online_security":0,"payment_method":2}'
```

## Models
- GradientBoostingClassifier
