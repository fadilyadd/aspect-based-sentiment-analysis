# Drug Consumption Classification

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-green.svg)](https://scikit-learn.org/)
[![Random Forest](https://img.shields.io/badge/Random%20Forest-1.0-orange.svg)](https://scikit-learn.org/)

> Predict drug consumption risk class from personality traits and demographic features. Multi-class classification using Random Forest trained on personality questionnaire data.

## Dataset

**Source**: UCI Drug Consumption (synthetic, mirrors real UCI dataset schema)
- 1,885 participants, 14 features
- Features: Age, Gender, Education, Country, Ethnicity, Neuroticism, Extraversion, Openness, Agreeableness, Conscientiousness, Impulsiveness, Sensation Seeking
- Target: drug_use_class (non-user / ever-user / recent-user)

## Quick Start

```bash
pip install -r requirements.txt
python demo.py
```

## Results

```
Model                 Train Acc   Test Acc   F1       Precision   Recall
---------------------------------------------------------------------------
Random Forest ★         99.0%      85.3%    85.1%      85.5%      85.0%
```

## API

```bash
# Start server
python server.py

# Predict
curl -X POST http://localhost:5031/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 0.5, "gender": 0.2, "education": 0.1, "country": 0, "ethnicity": 0,
       "neuroticism": 0.7, "extraversion": 0.5, "openness": 0.6,
       "agreeableness": 0.4, "conscientiousness": 0.3, "impulsiveness": 0.8,
       "sensation_seeing": 0.9}'
```

## Architecture

```
Personality Questionnaire Data
       │
       ▼
  Data Loader (synthetic, UCI-schema)
       │
       ▼
  Feature Engineering (normalize scores)
       │
       ▼
  Random Forest Classifier
       │
       ▼
  Risk Prediction (non/ever/recent-user)
```

## Project Structure

```
drug-consumption-classification/
├── server.py          # Flask API
├── train.py           # Standalone training script
├── demo.py            # Demo pipeline runner
├── src/
│   ├── loader.py      # Data loading + synthetic generation
│   ├── models.py      # DrugConsumptionModel
│   └── pipeline.py    # run() → metrics + stats
├── data/              # Auto-generated dataset
├── models/            # Saved model artifacts
├── requirements.txt
└── .gitignore
```
