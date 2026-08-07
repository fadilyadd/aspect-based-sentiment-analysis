# Extractive Text Summarization

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-green.svg)](https://scikit-learn.org/)

> Extractive text summarization using TF-IDF sentence scoring. Ranks sentences by their TF-IDF word importance and returns the top-K most informative sentences. No neural nets required.

## How It Works

1. Split text into sentences
2. Fit TF-IDF vectorizer on the corpus
3. Score each sentence by average TF-IDF of its words
4. Return top-K sentences in original order

## Quick Start

```bash
pip install -r requirements.txt
python demo.py
```

## Results

```
Article                   Original   Summary   Compression
---------------------------------------------------------------
Climate Change Ag.           6         2         33.3%
AI in Healthcare             6         2         33.3%
Remote Work Revolution       6         2         33.3%
```

## API

```bash
python server.py

# Summarize
curl -X POST http://localhost:6009/summarize \
  -H "Content-Type: application/json" \
  -d '{"text": "Your long article text here...", "top_k": 3}'
```

## Project Structure

```
text-summarization-extractive/
├── server.py      # Flask API — POST /summarize, GET /health
├── train.py       # Train and save model
├── demo.py        # Demo with sample articles
├── src/
│   ├── loader.py   # Data loading
│   ├── models.py  # SummarizerModel (TF-IDF sentence scoring)
│   └── pipeline.py # Pipeline for evaluation
├── requirements.txt
└── .gitignore
```
