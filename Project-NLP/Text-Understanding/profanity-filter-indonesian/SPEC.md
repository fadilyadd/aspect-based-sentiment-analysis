# SPEC: Indonesian Profanity Filter

## 1. Project Overview
- **Name**: profanity-filter-indonesian
- **Type**: NLP Binary Classification + Text Sanitization
- **Summary**: Detect and sanitize Indonesian profanity using keyword matching + RandomForest
- **Port**: 7025

## 2. Data
- **Samples**: 300 synthetic Indonesian texts
- **Features**: text → is_clean (0/1), sanitized_text
- **Generation**: numpy random (seed=42) with Indonesian profanity keyword lists

## 3. Model
- **Detection**: Keyword matching + RandomForestClassifier (n_estimators=100, random_state=42)
- **Sanitization**: Replace profanity with asterisks (*)
- **Metric**: Precision, Recall

## 4. API Endpoints
- `GET /` — Health check
- `POST /filter` — Body: `{"text": "..."}` → `{"is_clean": true/false, "sanitized_text": "...", "profanity_found": [...]}`
- `POST /batch` — Body: `{"texts": [...]}` → `[{"is_clean":..., "sanitized_text":...}]`

## 5. Files
- `train.py` — Generate data, train model, save to models/
- `server.py` — Flask app on port 7025
- `demo.py` — CLI demo, calls server endpoints
- `src/__init__.py`, `src/loader.py`, `src/models.py`, `src/pipeline.py`
- `models/` — model.pkl, vectorizer.pkl, profanity_list.pkl
