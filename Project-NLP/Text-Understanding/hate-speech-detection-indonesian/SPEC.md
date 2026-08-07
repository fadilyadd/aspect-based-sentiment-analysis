# SPEC: Hate Speech Detection (Indonesian)

## Project
- **Name**: hate-speech-detection-indonesian
- **Type**: NLP Fullstack
- **Port**: 7014
- **Task**: Classify Indonesian comments as hate or no_hate

## Data
- 500 synthetic Indonesian comments
- Fields: comment_text, label (hate/no_hate)
- Generated via numpy.random (seed=42)

## Architecture
- `src/loader.py` — generate & load 500 Indonesian comments
- `src/models.py` — TF-IDF vectorizer + LogisticRegression classifier
- `src/pipeline.py` — predict(text) → {label, confidence}
- `src/__init__.py` — expose predict

## Model
- TF-IDF featurization of Indonesian text
- LogisticRegression binary classifier
- Labels: hate, no_hate

## Evaluation
- Accuracy and F1 score on held-out test set

## API
- POST /predict { "text": "..." } → { "label": "hate|no_hate", "confidence": 0.XX }
- GET /health → { "status": "ok" }

## Success Criteria
- demo.py runs end-to-end without error
- Server starts on port 7014
- Prediction returns label and confidence
