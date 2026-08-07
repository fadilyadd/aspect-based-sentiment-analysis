# Intent Recognition Multilingual - Specification

## Goal
Recognize intent and language from user queries in 4 languages.

## Inputs
- 48 hand-crafted queries in Indonesian, English, French, Spanish
- 6 intent categories: greeting, booking, info_request, complaint, thanks, goodbye

## Outputs
- Intent label + confidence
- Language code + confidence

## Architecture
- TF-IDF vectorizer (max_features=300, bigrams)
- MultiOutputClassifier wrapping RandomForest (50 trees)
- Two output heads: intent and language

## Evaluation
- Per-output accuracy on 20% holdout test set