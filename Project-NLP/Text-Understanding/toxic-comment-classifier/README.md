# Toxic Comment Classifier NLP

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Port](https://img.shields.io/badge/Port-6006-orange.svg)

A fullstack NLP application for classifying comments as toxic or non-toxic using TF-IDF vectorization and Logistic Regression.

## Overview

This project classifies user-generated comments as **TOXIC** or **NON-TOXIC**. It uses a TF-IDF + Logistic Regression pipeline with character n-grams to capture subtle patterns of toxicity.

## Dataset

- **Source**: Kaggle [Toxic Comments Dataset](https://www.kaggle.com/datasets/julianb25/toxic-comments-dataset)
- **Features**: `comment_text`
- **Target**: `is_toxic` (binary: 0 = non-toxic, 1 = toxic)
- **Size**: ~1,600 annotated comments

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   Input     │ ──▶ │  TF-IDF Vec  │ ──▶ │    LogReg   │
│  (comment)  │     │ (char ngram) │     │  Classifier │
└─────────────┘     └──────────────┘     └─────────────┘
                                                │
                                                ▼
                                         ┌─────────────┐
                                         │   Toxic?    │
                                         │  + Probability│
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
curl http://localhost:6006/health
```
**Response:**
```json
{
  "status": "healthy",
  "model": "toxic-comment-classifier"
}
```

### POST /predict
```bash
curl -X POST http://localhost:6006/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This is a wonderful article, thank you for sharing!"}'
```
**Response:**
```json
{
  "prediction": "NON-TOXIC",
  "confidence": 0.98,
  "label": 0
}
```

## Model Details

| Component | Details |
|-----------|---------|
| Vectorizer | TfidfVectorizer (analyzer='char_wb', ngram_range=(2,6), max_features=8000) |
| Classifier | LogisticRegression (C=1.0, class_weight='balanced') |
| Validation | 80/20 train-test split |
| Metric | Accuracy, Precision, Recall, F1 |

## Project Structure

```
toxic-comment-classifier/
├── server.py           # Flask API server
├── train.py            # Model training script
├── demo.py             # Demo/test script
├── src/
│   ├── loader.py       # Data loading + synthetic generation
│   ├── models.py       # Model definition (TF-IDF + LogisticRegression)
│   └── pipeline.py     # Pipeline class with metrics
├── data/
│   └── dataset.csv     # Training data (auto-generated if missing)
├── models/
│   └── toxic_model.pkl  # Trained model
├── README.md
├── requirements.txt
└── .gitignore
```
