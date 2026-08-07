# Legal Document Classification

Classify legal documents into: contract, regulation, ruling, agreement.

## Quick Start

```bash
pip install -r requirements.txt
python train.py     # generate models/
python demo.py       # run demo
python server.py     # start API server on port 7015
```

## API

```bash
curl -X POST http://localhost:7015/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "Legal document text here..."}'
```

## Architecture
- `src/loader.py` — synthetic legal corpus (300 documents, 4 categories)
- `src/models.py` — TF-IDF + RandomForest multi-class classifier
- `src/pipeline.py` — classification pipeline
- `train.py` — train classifier, save to models/
- `demo.py` — self-check: classify samples, print report
- `server.py` — Flask API server

## Model
TF-IDF + RandomForest multi-class classifier. Synthetic data with seed=42.
