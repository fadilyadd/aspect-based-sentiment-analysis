# Abalone Age Classification

RandomForest classifier to predict abalone age class from physical measurements.

## Quick Start
```
pip install -r requirements.txt
python train.py
python demo.py
python server.py
```

## API
- GET /health
- POST /predict {"features": [Sex_encoded, Length, Diameter, Height, Whole_weight, Shucked_weight, Viscera_weight, Shell_weight]}
