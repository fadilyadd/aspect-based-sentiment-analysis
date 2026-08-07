# SPEC: Emotion Detection from Text

## 1. Project Overview
- **Name**: emotion-detection-text
- **Type**: NLP Classification
- **Summary**: Classify text into emotion categories using TF-IDF + RandomForest
- **Port**: 7021

## 2. Data
- **Samples**: 400 synthetic texts
- **Features**: text → emotion
- **Labels**: happy, sad, angry, fearful, surprised, neutral
- **Generation**: numpy random (seed=42) with keyword-based emotion assignment + noise

## 3. Model
- **Vectorizer**: TF-IDF (max_features=1000, ngram_range=(1,2))
- **Classifier**: RandomForestClassifier (n_estimators=100, random_state=42)
- **Metric**: Accuracy

## 4. API Endpoints
- `GET /` — Health check
- `POST /predict` — Body: `{"text": "..."}` → `{"emotion": "...", "confidence": 0.x}`
- `POST /batch` — Body: `{"texts": [...]}` → `[{"emotion":..., "confidence":...}]`

## 5. Files
- `train.py` — Generate data, train model, save to models/
- `server.py` — Flask app on port 7021
- `demo.py` — CLI demo, calls server endpoints
- `src/__init__.py`, `src/loader.py`, `src/models.py`, `src/pipeline.py`
- `models/` — model.pkl, vectorizer.pkl
