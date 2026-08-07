# Language Detection NLP

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Port](https://img.shields.io/badge/Port-6005-orange.svg)

A fullstack NLP application for detecting the language of text snippets using TF-IDF vectorization and LightGBM multi-class classification.

## Overview

This project identifies the language of a given text snippet from 17 supported languages. It uses a TF-IDF + LightGBM pipeline trained on multilingual text samples.

## Dataset

- **Source**: Kaggle [Language Detection Dataset](https://www.kaggle.com/datasets/basilismail/language-detection)
- **Features**: `text` (short text snippets, 10–100 chars)
- **Target**: `language` (17 languages)
- **Size**: ~1,000+ samples across 17 languages

## Supported Languages

English, French, Spanish, German, Russian, Chinese, Japanese, Korean, Arabic, Portuguese, Italian, Dutch, Polish, Turkish, Hindi, Swedish, Greek

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   Input     │ ──▶ │  TF-IDF Vec  │ ──▶ │  LightGBM   │
│   (text)    │     │  (char ngram)│     │  Multi-class│
└─────────────┘     └──────────────┘     └─────────────┘
                                                │
                                                ▼
                                         ┌─────────────┐
                                         │  Detected   │
                                         │  Language   │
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
curl http://localhost:6005/health
```
**Response:**
```json
{
  "status": "healthy",
  "model": "language-detection"
}
```

### POST /detect
```bash
curl -X POST http://localhost:6005/detect \
  -H "Content-Type: application/json" \
  -d '{"text": "Bonjour tout le monde, comment allez-vous aujourdhui?"}'
```
**Response:**
```json
{
  "language": "French",
  "confidence": 0.96,
  "all_probabilities": {
    "English": 0.01, "French": 0.96, "Spanish": 0.02, ...
  }
}
```

## Model Details

| Component | Details |
|-----------|---------|
| Vectorizer | TfidfVectorizer (analyzer='char_wb', ngram_range=(2,5), max_features=5000) |
| Classifier | LightGBM (n_estimators=300, num_leaves=31, multi-class) |
| Validation | 80/20 train-test split |
| Metric | Accuracy, Macro F1 |

## Project Structure

```
language-detection/
├── server.py           # Flask API server
├── train.py            # Model training script
├── demo.py             # Demo/test script
├── src/
│   ├── loader.py       # Data loading + synthetic generation
│   ├── models.py       # Model definition (TF-IDF + LightGBM)
│   └── pipeline.py     # Pipeline class with metrics
├── data/
│   └── dataset.csv     # Training data (auto-generated if missing)
├── models/
│   └── lang_detect_model.pkl  # Trained model
├── README.md
├── requirements.txt
└── .gitignore
```
