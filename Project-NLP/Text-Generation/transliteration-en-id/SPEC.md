# SPEC: English to Indonesian Transliteration

## 1. Project Overview
- **Name**: transliteration-en-id
- **Type**: NLP Sequence-to-Sequence
- **Summary**: Convert English words to Indonesian phonetic spellings using rule-based character mapping
- **Port**: 7024

## 2. Data
- **Samples**: 200 synthetic word pairs
- **Features**: english_word → indonesian_phonetic
- **Generation**: numpy random (seed=42) with phonetic rules + noise

## 3. Model
- **Approach**: Rule-based character mapping (phonetic grapheme-to-phoneme)
- **Rules**: English-to-Indonesian phonetic equivalents (c→k, j→j, etc.)
- **Metric**: Character-level accuracy

## 4. API Endpoints
- `GET /` — Health check
- `POST /transliterate` — Body: `{"word": "..."}` → `{"original": "...", "transliterated": "..."}`
- `POST /batch` — Body: `{"words": [...]}` → `[{"original":..., "transliterated":...}]`

## 5. Files
- `train.py` — Generate data, apply transliteration, save to models/
- `server.py` — Flask app on port 7024
- `demo.py` — CLI demo, calls server endpoints
- `src/__init__.py`, `src/loader.py`, `src/models.py`, `src/pipeline.py`
- `models/` — transliteration_rules.pkl
