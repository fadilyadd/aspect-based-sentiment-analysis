# SPEC: Keyword Extraction (TextRank)

## Project
- **Name**: keyword-extraction
- **Type**: NLP Fullstack
- **Port**: 7012
- **Task**: Extract top-5 keywords from documents

## Data
- 200 synthetic documents
- Fields: doc_id, doc_text
- Generated via numpy.random (seed=42)

## Architecture
- `src/loader.py` — generate & load 200 documents
- `src/models.py` — TF-IDF vectorizer + word graph for TextRank
- `src/pipeline.py` — extract_keywords(text, top_k=5) → list[str]
- `src/__init__.py` — expose extract_keywords

## Model
- TF-IDF vectorization of corpus
- Word co-occurrence graph with PageRank-inspired scoring
- Extract top-k keywords per document

## Evaluation
- Precision@5 against ground-truth keyword sets

## API
- POST /keywords { "text": "...", "top_k": 5 } → { "keywords": [...] }
- GET /health → { "status": "ok" }

## Success Criteria
- demo.py runs end-to-end without error
- Server starts on port 7012
- Keywords returned as list of strings
