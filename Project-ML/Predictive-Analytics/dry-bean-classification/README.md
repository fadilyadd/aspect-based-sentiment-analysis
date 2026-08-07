# Dry Bean Classification

SVM classifier to classify dry beans into 3 types: Sekeli, Bombay, CA.

## Quick Start
```
pip install -r requirements.txt
python train.py
python demo.py
python server.py
```

## API
- GET /health
- POST /predict {"features": [Area, Perimeter, MajorAxisLength, MinorAxisLength, AspectRation, Eccentricity, ConvexArea, EquivDiameter]}
