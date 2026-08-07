# SPEC.md — Music Mood Classification

## 1. Project Overview
- **Name**: Music Mood Classification
- **Type**: Multiclass Classification ML fullstack project
- **Summary**: Classifies music tracks by mood (happy/sad/angry/relaxed/anxious) using RandomForest and GradientBoosting.
- **Target Users**: Music recommendation systems, playlist curators

## 2. Data
- 500 synthetic samples, seed=42
- Features: tempo, energy, loudness, valence, danceability, acousticness, instrumentalness, speechiness
- Target: mood (happy, sad, angry, relaxed, anxious)

## 3. ML Pipeline
- Models: RandomForestClassifier, GradientBoostingClassifier
- Metrics: Classification report
- Train/test split: 80/20
- Preprocessing: StandardScaler

## 4. API
- Port: 6024
- POST /predict — JSON input → predicted mood
- GET /health — health check

## 5. Files
- demo.py, server.py, train.py
- src/{__init__,loader,models,pipeline}.py
- models/ (trained artifacts)
- README.md, requirements.txt, LICENSE, .gitignore, SPEC.md
