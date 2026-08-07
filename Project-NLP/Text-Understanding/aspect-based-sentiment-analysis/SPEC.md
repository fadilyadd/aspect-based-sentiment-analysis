# SPEC: Aspect-Based Sentiment Analysis (ABSA)

## Project Overview
ABSA classifies sentiment (positive/negative/neutral) per aspect (service, food, ambiance, price) of a review.
Full pipeline: synthetic data generation → TF-IDF + LogisticRegression per aspect → Flask API.

## Synthetic Data
- 500 reviews generated with numpy random seed 42
- Fields: review_text, rating (1-5), aspect_sentiments{service,food,ambiance,price}

## Model
- TF-IDF vectorizer (unigrams+bigrams, max_features=3000)
- LogisticRegression per aspect (4 models total)
- Train/test split 80/20

## Ports
- Server: 7001

## Success Criteria
- demo.py runs without error, reports per-aspect accuracy
- server.py starts, /predict endpoint works
