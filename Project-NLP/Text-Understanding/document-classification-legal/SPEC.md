# SPEC: Legal Document Classification

## Project
- **Name**: document-classification-legal
- **Type**: NLP Fullstack
- **Port**: 7015
- **Task**: Classify legal documents into categories

## Data
- 300 synthetic legal documents
- Fields: doc_text, category (contract/regulation/ruling/agreement)
- Generated via numpy.random (seed=42)

## Architecture
- `src/loader.py` — generate & load 300 legal documents
- `src/models.py` — TF-IDF vectorizer + RandomForest classifier
- `src/pipeline.py` — classify(text) → {category, confidence}
- `src/__init__.py` — expose classify

## Model
- TF-IDF featurization of legal text
- RandomForest multi-class classifier
- Categories: contract, regulation, ruling, agreement

## Evaluation
- Classification report: precision, recall, F1 per category

## API
- POST /classify { "text": "..." } → { "category": "...", "confidence": 0.XX }
- GET /health → { "status": "ok" }

## Success Criteria
- demo.py runs end-to-end without error
- Server starts on port 7015
- Classification returns category and confidence
