# Multilingual Translation EN→ID

English to Indonesian translation using dictionary-based word replacement.

## Quick Start

```bash
pip install -r requirements.txt
python train.py     # generate models/
python demo.py       # run demo
python server.py     # start API server on port 7011
```

## API

```bash
curl -X POST http://localhost:7011/translate \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, how are you today?"}'
```

## Architecture
- `src/loader.py` — synthetic EN→ID parallel corpus generation
- `src/models.py` — bilingual dictionary + word replacement translator
- `src/pipeline.py` — translation pipeline with token overlap scoring
- `train.py` — build bilingual dictionary from corpus, save to models/
- `demo.py` — run self-check: translate sample, print results
- `server.py` — Flask API server

## Model
Dictionary-based word replacement (no transformer). Synthetic data with seed=42.
