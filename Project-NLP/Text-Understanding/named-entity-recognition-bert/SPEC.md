# SPEC: Named-Entity Recognition (BERT-style)

## Project Overview
NER at token level: PER, LOC, ORG, O (outside). Uses rule-based extraction + CRF-style fallback.
Full pipeline: synthetic data → rule-based + simple model → Flask API.

## Synthetic Data
- 200 sentences with entities
- Fields: sentence_text, NER_labels (list of per-token labels)

## Model
- Rule-based entity extraction (caps, keywords, patterns)
- RandomForest on token features for tag prediction
- Token-level F1 evaluation

## Ports
- Server: 7002

## Success Criteria
- demo.py runs without error, reports token-level F1
- server.py starts, /predict endpoint works
