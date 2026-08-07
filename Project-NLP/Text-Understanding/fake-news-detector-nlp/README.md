# Fake News Detector NLP

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Port](https://img.shields.io/badge/Port-6004-orange.svg)

A fullstack NLP application for detecting fake news articles using TF-IDF vectorization and XGBoost classification.

## Overview

This project classifies news articles as **REAL** or **FAKE** based on their title and text content. It uses a TF-IDF + XGBoost pipeline trained on a labeled dataset of ~72K news articles.

## Dataset

- **Source**: Kaggle [Fake News Detection Dataset](https://www.kaggle.com/datasets/jruvika/fake-news)
- **Features**: `title`, `text`
- **Target**: `label` (0 = Real, 1 = Fake)
- **Size**: ~72,134 articles

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   Input     │ ──▶ │  TF-IDF Vec  │ ──▶ │   XGBoost   │
│ (title+text)│     │  (sklearn)   │     │  Classifier │
└─────────────┘     └──────────────┘     └─────────────┘
                                                │
                                                ▼
                                         ┌─────────────┐
                                         │  Prediction │
                                         │  + Confidence│
                                         └─────────────┘
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train.py
```
This will download/generate data, train the model, and save it to `models/fake_news_model.pkl`.

### 3. Run the Server
```bash
python server.py
```

### 4. Run Demo
```bash
python demo.py
```

## API Reference

### GET /health
```bash
curl http://localhost:6004/health
```
**Response:**
```json
{
  "status": "healthy",
  "model": "fake-news-detector"
}
```

### POST /predict
```bash
curl -X POST http://localhost:6004/predict \
  -H "Content-Type: application/json" \
  -d '{"title": "Breaking: Scientists discover cure", "text": "In a groundbreaking study..."}'
```
**Response:**
```json
{
  "prediction": "FAKE",
  "confidence": 0.87,
  "label": 1
}
```

## Model Details

| Component | Details |
|-----------|---------|
| Vectorizer | TfidfVectorizer (max_features=10000, ngram_range=(1,2)) |
| Classifier | XGBoost (n_estimators=200, max_depth=6) |
| Validation | 80/20 train-test split |
| Metric | Accuracy, Precision, Recall, F1 |

## Project Structure

```
fake-news-detector-nlp/
├── server.py           # Flask API server
├── train.py            # Model training script
├── demo.py             # Demo/test script
├── src/
│   ├── loader.py       # Data loading + synthetic generation
│   ├── models.py       # Model definition (TF-IDF + XGBoost)
│   └── pipeline.py     # Pipeline class with metrics
├── data/
│   └── dataset.csv     # Training data (auto-generated if missing)
├── models/
│   └── fake_news_model.pkl  # Trained model
├── README.md
├── requirements.txt
└── .gitignore
```
