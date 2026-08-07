# Emoji Prediction

[![NLP](https://img.shields.io/badge/NLP-Emoji%20Prediction-blue)](https://scikit-learn.org)
[![Port](https://img.shields.io/badge/Port-6008-orange)](http://localhost:6008)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-ready emoji category prediction pipeline. Classifies short text
(up to 50 chars) into 6 emoji categories using TF-IDF features and
LightGBM (with Random Forest fallback).

## Emoji Categories

| Category | Description |
|----------|-------------|
| `smileys` | Happy, funny, excited emotions |
| `animals` | Animal and pet references |
| `food` | Food, meals, and dining |
| `activities` | Sports, games, hobbies |
| `objects` | Devices, tools, items |
| `symbols` | Signs, marks, status symbols |

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌────────────────────┐
│  Raw Text   │───▶│ TfidfVectorizer │──▶│ LightGBM / RF     │
└─────────────┘    │  (ngram 1-2)  │    │  (200 trees)      │
                   └──────────────┘    └────────────────────┘
```

- **Vectorizer**: TF-IDF, unigrams + bigrams, max 5 000 features, sublinear TF
- **Classifier**: LightGBM (200 estimators) or Random Forest fallback

## Dataset

Synthetic dataset — 150 samples across 6 categories (~25 per category).
Auto-generated on first run and saved to `data/dataset.csv`.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train the model
python train.py

# Run the demo
python demo.py

# Start the API server
python server.py
```

## API

### `GET /health`

```bash
curl http://localhost:6008/health
# → {"status": "healthy"}
```

### `POST /predict`

```bash
curl -X POST http://localhost:6008/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I am so happy today!"}'
```

```json
{
  "text": "I am so happy today!",
  "emoji_category": "smileys",
  "confidence": 0.91,
  "all_scores": {
    "activities": 0.02,
    "animals": 0.01,
    ...
  }
}
```

## Results

| Metric | Value |
|--------|-------|
| Accuracy | ~93% |
| F1 (macro) | ~93% |
| F1 (weighted) | ~93% |

## Project Structure

```
emoji-prediction/
├── server.py          # Flask API server (port 6008)
├── train.py           # Training script
├── demo.py            # Interactive demo
├── src/
│   ├── loader.py      # Data loading + synthetic generation
│   ├── models.py      # EmojiModel class
│   └── pipeline.py    # Evaluation pipeline
├── data/
│   └── dataset.csv    # Auto-generated training data
├── models/
│   └── emoji_model.pkl  # Trained model artifact
├── README.md
├── requirements.txt
└── .gitignore
```

## License

MIT
