# Banknote Authentication

Binary classification to detect fake/real banknotes using physical features.

## Quick Start
```
pip install -r requirements.txt
python train.py
python demo.py
python server.py
```

## API
- GET /health
- POST /predict {"features": [variance, skewness, curtosis, entropy]}
