# Crop Recommendation System

ML-powered crop recommendation based on soil nutrients and environmental conditions.

## Quick Start

```bash
pip install -r requirements.txt
python train.py     # Train and save models
python demo.py      # Test predictions
python server.py    # Start API server on port 6011
```

## API

```bash
curl -X POST http://localhost:6011/predict \
  -H "Content-Type: application/json" \
  -d '{"N":80,"P":45,"K":40,"temperature":25,"humidity":70,"ph":6.5,"rainfall":150}'
```

## Models
- DecisionTreeClassifier
- RandomForestClassifier
