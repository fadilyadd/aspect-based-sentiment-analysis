# Keyword Extraction (TextRank)

Extract top keywords from documents using TF-IDF + TextRank.

## Quick Start

```bash
pip install -r requirements.txt
python train.py     # generate models/
python demo.py       # run demo
python server.py     # start API server on port 7012
```

## API

```bash
curl -X POST http://localhost:7012/keywords \
  -H "Content-Type: application/json" \
  -d '{"text": "Your document text here...", "top_k": 5}'
```

## Architecture
- `src/loader.py` — synthetic document corpus generation
- `src/models.py` — TF-IDF + word co-occurrence TextRank scorer
- `src/pipeline.py` — keyword extraction pipeline
- `train.py` — train TF-IDF, build word graph, save to models/
- `demo.py` — self-check: extract keywords, print results
- `server.py` — Flask API server

## Model
TF-IDF + PageRank-inspired word scoring. Synthetic data with seed=42.
