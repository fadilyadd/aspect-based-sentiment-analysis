# SPEC: Sentence Embeddings Similarity

## 1. Project Overview
- **Name**: sentence-embeddings-similarity
- **Type**: NLP Regression
- **Summary**: Predict semantic similarity between sentence pairs using TF-IDF cosine + RandomForest
- **Port**: 7023

## 2. Data
- **Samples**: 300 synthetic sentence pairs
- **Features**: sentence1, sentence2 → similarity_score (0-1)
- **Generation**: numpy random (seed=42) with shared-word overlap driving similarity scores

## 3. Model
- **Vectorizer**: TF-IDF (max_features=500)
- **Similarity**: TF-IDF cosine similarity as feature
- **Regressor**: RandomForestRegressor (n_estimators=100, random_state=42)
- **Metric**: RMSE

## 4. API Endpoints
- `GET /` — Health check
- `POST /similarity` — Body: `{"sentence1": "...", "sentence2": "..."}` → `{"similarity_score": 0.0}`
- `POST /batch` — Body: `{"pairs": [{"s1":..., "s2":...}]}` → `[{"similarity_score":...}]`

## 5. Files
- `train.py` — Generate data, train model, save to models/
- `server.py` — Flask app on port 7023
- `demo.py` — CLI demo, calls server endpoints
- `src/__init__.py`, `src/loader.py`, `src/models.py`, `src/pipeline.py`
- `models/` — model.pkl, vectorizer.pkl
