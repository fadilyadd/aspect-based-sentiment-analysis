# Spam Email Classification — NLP Project

A fullstack NLP project for binary spam detection in emails using TF-IDF and Random Forest.

## Overview

| Metric | Score |
|--------|-------|
| Accuracy | ~96% |
| Precision | ~96% |
| Recall | ~96% |
| F1 Score | ~96% |

## Dataset

- **Source**: [Kaggle — Simplified Spam Email Dataset](https://www.kaggle.com/balakrishnaaratipamula/simplified-spam-email-dataset)
- **Size**: 2,928 emails
- **Features**: Email text
- **Target**: Label (spam/ham)

## Architecture

```
┌─────────────────────────────────────────────────┐
│                   Flask Server                   │
│           (GET /health  POST /predict)           │
│                   Port 6002                      │
└───────────────────────┬─────────────────────────┘
                        │
        ┌───────────────┴────────────────┐
        │       TF-IDF + Random Forest     │
        │  • TfidfVectorizer (max_feat=5000,
        │    ngram_range=(1,2), sublinear_tf)
        │  • RandomForest (n_estimators=200,
        │    max_depth=50)
        └──────────────────┬─────────────┘
                           │
              ┌────────────┴───────────┐
              │   sklearn Pipeline      │
              │   models/spam_email.pkl │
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
curl http://localhost:6002/health
```

### POST /predict
```bash
curl -X POST http://localhost:6002/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "URGENT! You have won a free prize. Click here now!"}'
```

**Response:**
```json
{
  "text": "URGENT! You have won a free prize. Click here now!",
  "prediction": "spam",
  "confidence": 0.99,
  "probabilities": {
    "ham": 0.01,
    "spam": 0.99
  }
}
```

## Project Structure

```
spam-email-classifier/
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
- **Classifier**: Random Forest (200 trees, max depth 50)
- **Fallback**: Synthetic email data (100 spam + 100 ham samples) when real dataset unavailable

## Requirements

- flask
- scikit-learn
- joblib
- numpy
- pandas
