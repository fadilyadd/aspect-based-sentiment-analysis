# SPEC: Extractive Question Answering

## Project Overview
Given a context paragraph and question, predict answer span (start, end token indices).
Full pipeline: synthetic data → keyword overlap + RandomForest span prediction → Flask API.

## Synthetic Data
- 200 context-question-answer triples
- Fields: context, question, answer, start_idx, end_idx

## Model
- Keyword overlap scoring
- RandomForest for span boundary prediction
- Exact match evaluation

## Ports
- Server: 7004

## Success Criteria
- demo.py runs without error, reports exact match rate
- server.py starts, /predict endpoint works
