# Skin Lesion Classification

ML multiclass classification project classifying skin lesions.

## Quick Start

```bash
pip install -r requirements.txt
python train.py      # train models
python demo.py        # run demo
python server.py      # start API server (port 6023)
```

## API

```
GET  /health
POST /predict  {"asymmetry_score":0.2,"border_irregularity":0.3,"color_variation":0.1,"diameter":5.0,"evolution":0}
```

## Models: SVM, RandomForestClassifier

## Metrics: Accuracy, Classification Report
