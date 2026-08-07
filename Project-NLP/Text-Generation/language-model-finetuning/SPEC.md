# SPEC: Language Model Fine-tuning Evaluation

## 1. Project Overview
- **Name**: language-model-finetuning
- **Type**: NLP Regression
- **Summary**: Evaluate synthetic text completion quality using N-gram perplexity scoring
- **Port**: 7022

## 2. Data
- **Samples**: 200 synthetic prompt-completion pairs
- **Features**: prompt, completion → perplexity_score
- **Generation**: numpy random (seed=42) with n-gram statistics driving perplexity scores

## 3. Model
- **Approach**: N-gram language model (Kneser-Ney-like smoothing approximation)
- **Feature**: Character-level bigram/trigram probability
- **Metric**: Perplexity score (lower is better, synthetic target ~15-45)

## 4. API Endpoints
- `GET /` — Health check
- `POST /evaluate` — Body: `{"prompt": "...", "completion": "..."}` → `{"perplexity_score": 0.0}`
- `POST /batch` — Body: `{"pairs": [{"prompt":..., "completion":...}]}` → `[{"perplexity_score":...}]`

## 5. Files
- `train.py` — Generate data, train n-gram model, save to models/
- `server.py` — Flask app on port 7022
- `demo.py` — CLI demo, calls server endpoints
- `src/__init__.py`, `src/loader.py`, `src/models.py`, `src/pipeline.py`
- `models/` — ngram_model.pkl
