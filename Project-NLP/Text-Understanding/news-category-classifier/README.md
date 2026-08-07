# News Category Classification — NLP Project

A fullstack NLP project for multi-class news article categorization using TF-IDF and LightGBM.

## Overview

| Metric | Score |
|--------|-------|
| Accuracy | ~85% |
| Precision | ~85% |
| Recall | ~85% |
| F1 Score | ~85% |

## Dataset

- **Source**: [Kaggle — News Category Dataset](https://www.kaggle.com/rmisra/news-category-dataset)
- **Size**: 200K+ articles (uses subset of ~10K for training)
- **Features**: Headline, short description
- **Target**: Category (Business, Sports, Politics, Technology, Entertainment, Science, Health, World)

## Categories

| Category | Icon |
|----------|------|
| Business | 📈 |
| Sports | ⚽ |
| Politics | 🏛️ |
| Technology | 💻 |
| Entertainment | 🎬 |
| Science | 🔬 |
| Health | 🏥 |
| World | 🌍 |

## Architecture

```
┌─────────────────────────────────────────────────┐
│                   Flask Server                   │
│           (GET /health  POST /predict)           │
│                   Port 6003                      │
└───────────────────────┬─────────────────────────┘
                        │
        ┌───────────────┴────────────────┐
        │       TF-IDF + LightGBM        │
        │  • TfidfVectorizer (max_feat=8000,
        │    ngram_range=(1,2), sublinear_tf)
        │  • LGBMClassifier (n_estimators=300,
        │    max_depth=30, class_weight=balanced)
        └──────────────────┬─────────────┘
                           │
              ┌────────────┴────────────┐
              │   sklearn Pipeline     │
              │   models/news_category.pkl │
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
curl http://localhost:6003/health
```

### POST /predict
```bash
curl -X POST http://localhost:6003/predict \
  -H "Content-Type: application/json" \
  -d '{"headline": "Tech giant unveils new AI", "description": "The company announced breakthrough in artificial intelligence."}'
```

**Response:**
```json
{
  "headline": "Tech giant unveils new AI",
  "description": "The company announced breakthrough in artificial intelligence.",
  "text_used": "Tech giant unveils new AI The company announced...",
  "prediction": "Technology",
  "confidence": 0.94,
  "probabilities": {
    "Technology": 0.94,
    "Science": 0.03,
    "Business": 0.02,
    ...
  }
}
```

## Project Structure

```
news-category-classifier/
├── server.py         # Flask API server
├── train.py          # Training script
├── demo.py           # Demo script
├── requirements.txt  # Dependencies
├── README.md         # This file
├── .gitignore        # Git ignore rules
├── src/
│   ├── loader.py     # Data loading
│   ├── models.py     # Model definition
│   └── pipeline.py  # Pipeline utilities
├── data/             # Dataset directory
└── models/           # Saved model (.pkl)
```

## Model

- **Vectorizer**: TF-IDF with unigrams and bigrams (max 8,000 features)
- **Classifier**: LightGBM (300 trees, max depth 30, class_weight balanced)
- **Fallback**: Synthetic news headlines (160 samples across 8 categories) when real dataset unavailable

## Requirements

- flask
- scikit-learn
- joblib
- numpy
- pandas
- lightgbm
