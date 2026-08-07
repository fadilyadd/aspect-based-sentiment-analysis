# Energy Efficiency in Buildings

ML-powered prediction of heating and cooling loads for buildings.

## Quick Start

```bash
pip install -r requirements.txt
python train.py     # Train and save models
python demo.py      # Test predictions
python server.py    # Start API server on port 6015
```

## API

```bash
curl -X POST http://localhost:6015/predict \
  -H "Content-Type: application/json" \
  -d '{"relative_compactness":0.75,"surface_area":750,"wall_area":350,"roof_area":110,"overall_height":3.5,"orientation":2,"glazing_area":0.3,"glazing_area_distribution":1}'
```

## Models
- RandomForestRegressor
