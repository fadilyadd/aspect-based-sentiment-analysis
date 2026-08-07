# SPEC: Paraphrase Detection

## Project Overview
Binary classification: detect if two sentences are paraphrases (similar/dissimilar).
Full pipeline: synthetic data → TF-IDF cosine similarity + RandomForest → Flask API.

## Synthetic Data
- 300 sentence pairs
- Fields: sentence1, sentence2, label(similar/dissimilar)

## Model
- TF-IDF on both sentences + cosine similarity feature
- RandomForest classifier
- Train/test split 80/20

## Ports
- Server: 7003

## Success Criteria
- demo.py runs without error, reports accuracy
- server.py starts, /predict endpoint works
