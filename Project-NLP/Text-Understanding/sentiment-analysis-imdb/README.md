# IMDB Sentiment Analysis — NLP Project

A fullstack NLP project for binary sentiment classification of movie reviews using TF-IDF and Logistic Regression.

## Overview

| Metric | Score |
|--------|-------|
| Accuracy | ~92% |
| Precision | ~92% |
| Recall | ~92% |
| F1 Score | ~92% |

## Dataset

- **Source**: [Kaggle — IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- **Size**: 50,000 reviews (25K positive, 25K negative)
- **Features**: Review text
- **Target**: Sentiment (positive/negative)

## Architecture

```
┌─────────────────────────────────────────────────┐
│                   Flask Server                   │
│           (GET /health  POST /predict)           │
│                   Port 6001                      │
└───────────────────────┬─────────────────────────┘
                        │
        ┌───────────────┴────────────────┐
        │      TF-IDF + Logistic Reg     │
        │  • TfidfVectorizer (max_feat=5000,
        │    ngram_range=(1,2), sublinear_tf)
        │  • LogisticRegression (max_iter=1000)
        └──────────────────┬─────────────┘
                           │
              ┌────────────┴───────────┐
              │   sklearn Pipeline     │
              │   models/sentiment_imdb.pkl
              └────────────────────────┘
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train model and see demo
python demo.py

# Train only
python train.py

# Start API server
python server.py
```

## API

### GET /health
```bash
curl http://localhost:6001/health
```

### POST /predict
```bash
curl -X POST http://localhost:6001/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This movie was absolutely fantastic!"}'
```

**Response:**
```json
{
  "text": "This movie was absolutely fantastic!",
  "prediction": "positive",
  "confidence": 0.9823,
  "probabilities": {
    "positive": 0.9823,
    "negative": 0.0177
  }
}
```

## Project Structure

```
sentiment-analysis-imdb/
├── server.py         # Flask API server
├── train.py          # Training script
├── demo.py           # Demo script
├── requirements.txt  # Dependencies
├── README.md         # This file
├── .gitignore        # Git ignore rules
├── src/
│   ├── loader.py     # Data loading
│   ├── models.py     # Model definition
│   └── pipeline.py   # Pipeline utilities
├── data/             # Dataset directory
└── models/           # Saved model (.pkl)
```

## Model

- **Vectorizer**: TF-IDF with unigrams and bigrams (max 5,000 features)
- **Classifier**: Logistic Regression (C=1.0, max_iter=1000)
- **Fallback**: Synthetic movie review data (100 samples) when real dataset is unavailable

## Requirements

- flask
- scikit-learn
- joblib
- numpy
- pandas
