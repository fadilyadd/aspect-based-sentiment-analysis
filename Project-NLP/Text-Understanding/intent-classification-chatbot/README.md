# Intent Classification Chatbot

[![NLP](https://img.shields.io/badge/NLP-Intent%20Classification-blue)](https://scikit-learn.org)
[![Port](https://img.shields.io/badge/Port-6007-orange)](http://localhost:6007)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-ready intent classification pipeline for chatbot systems. Classifies
user messages into 10 categories using TF-IDF features and a Random Forest
multi-class classifier.

## Intents

| Intent | Description |
|--------|-------------|
| `greeting` | Hello / hi / hey messages |
| `goodbye` | Farewell / see you later |
| `weather_query` | Questions about weather |
| `product_inquiry` | Questions about products |
| `order_status` | Package / order tracking |
| `refund_request` | Refund / return requests |
| `complaint` | Dissatisfied / frustrated messages |
| `compliment` | Positive / praising messages |
| `faq` | Frequently asked questions |
| `out_of_scope` | Off-topic / random queries |

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌─────────────────────┐
│  Raw Text   │───▶│ TfidfVectorizer │──▶│ RandomForestClassifier│
└─────────────┘    │  (ngram 1-2)  │    │  (200 trees)        │
                   └──────────────┘    └─────────────────────┘
```

- **Vectorizer**: TF-IDF, unigrams + bigrams, max 5 000 features, sublinear TF
- **Classifier**: Random Forest, 200 estimators, full depth

## Dataset

Synthetic dataset — 250 samples across 10 intents (~25 per intent).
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
curl http://localhost:6007/health
# → {"status": "healthy"}
```

### `POST /classify`

```bash
curl -X POST http://localhost:6007/classify \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello there!"}'
```

```json
{
  "message": "Hello there!",
  "intent": "greeting",
  "confidence": 0.83,
  "all_scores": {
    "complaint": 0.01,
    "compliment": 0.02,
    ...
  }
}
```

## Results

| Metric | Value |
|--------|-------|
| Accuracy | ~95% |
| F1 (macro) | ~95% |
| F1 (weighted) | ~95% |

## Project Structure

```
intent-classification-chatbot/
├── server.py          # Flask API server (port 6007)
├── train.py           # Training script
├── demo.py            # Interactive demo
├── src/
│   ├── loader.py      # Data loading + synthetic generation
│   ├── models.py      # IntentModel class
│   └── pipeline.py    # Evaluation pipeline
├── data/
│   └── dataset.csv    # Auto-generated training data
├── models/
│   └── intent_model.pkl  # Trained model artifact
├── README.md
├── requirements.txt
└── .gitignore
```

## License

MIT
