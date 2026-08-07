# SPEC: Multilingual Translation EN→ID

## Project
- **Name**: multilingual-translation
- **Type**: NLP Fullstack
- **Port**: 7011
- **Task**: English to Indonesian sentence translation

## Data
- 300 synthetic English-Indonesian sentence pairs
- Generated via numpy.random (seed=42)

## Architecture
- `src/loader.py` — generate & load 300 EN→ID sentence pairs
- `src/models.py` — dictionary-based word replacement translator
- `src/pipeline.py` — translate_pipeline(text) → Indonesian text
- `src/__init__.py` — expose translate_pipeline

## Model
- Dictionary-based word replacement using a bilingual vocabulary
- No real transformer — synthetic baseline
- Evaluation: token overlap score

## API
- POST /translate { "text": "..." } → { "translation": "...", "score": 0.XX }
- GET /health → { "status": "ok" }

## Success Criteria
- demo.py runs end-to-end without error
- Server starts on port 7011
- Translation returns a result with score
