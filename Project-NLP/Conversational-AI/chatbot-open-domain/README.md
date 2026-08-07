# Open-Domain Chatbot

Retrieve bot responses using TF-IDF cosine similarity retrieval.

## Quick Start

```bash
pip install -r requirements.txt
python train.py     # generate models/
python demo.py       # run demo
python server.py     # start API server on port 7013
```

## API

```bash
curl -X POST http://localhost:7013/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "How is the weather today?"}'
```

## Architecture
- `src/loader.py` — synthetic intent-response corpus (100 intents × 3)
- `src/models.py` — TF-IDF vectorizer + cosine similarity retriever
- `src/pipeline.py` — chatbot pipeline
- `train.py` — fit TF-IDF on corpus, save to models/
- `demo.py` — self-check: query chatbot, print response
- `server.py` — Flask API server

## Model
TF-IDF + cosine similarity retrieval. No generative model. Synthetic data with seed=42.
