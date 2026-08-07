# Hate Speech Detection (Indonesian)

Classify Indonesian comments as hate or non-hate speech.

## Quick Start

```bash
pip install -r requirements.txt
python train.py     # generate models/
python demo.py       # run demo
python server.py     # start API server on port 7014
```

## API

```bash
curl -X POST http://localhost:7014/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Indonesian comment here..."}'
```

## Architecture
- `src/loader.py` — synthetic Indonesian hate speech corpus (500 comments)
- `src/models.py` — TF-IDF + LogisticRegression classifier
- `src/pipeline.py` — prediction pipeline
- `train.py` — train classifier, save to models/
- `demo.py` — self-check: classify samples, print metrics
- `server.py` — Flask API server

## Model
TF-IDF + LogisticRegression binary classifier. Synthetic data with seed=42.
