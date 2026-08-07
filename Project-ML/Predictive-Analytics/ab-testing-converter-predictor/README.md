# 🎯 A/B Testing Converter Predictor

> Machine Learning API for predicting A/B test conversion outcomes using dual LightGBM models.

[![Python 3.11](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LightGBM](https://img.shields.io/badge/lightgbm-4.3+-green.svg)](https://lightgbm.readthedocs.io/)
[![Flask](https://img.shields.io/badge/flask-3.0+-red.svg)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📋 Overview

Predicts **conversion outcomes** from A/B testing experiments. Provides both binary classification (will this experiment convert?) and regression (what is the expected conversion rate?). Built with dual LightGBM models and served via a Flask REST API.

## 📊 Dataset

- **Source**: Synthetic dataset inspired by [Kaggle A/B Testing Dataset](https://www.kaggle.com/datasets/zga123神仙/a-b-testing-dataset)
- **Records**: 100,000 generated samples
- **Target**: `conversion_rate` (regression) + `is_converting` (binary classification)
- **Features**: `impression_count`, `click_count`, `avg_bid`, `avg_quality_score`, `landing_page_score`, `device_type`, `traffic_source`, `day_of_week`, `hour_of_day`

> When no CSV is present in `data/`, the loader auto-generates realistic synthetic data.

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python train.py
```

### 3. Run the API server

```bash
python server.py
```

### 4. Run the demo

```bash
python demo.py
```

### 5. Query the API

```bash
# Health check
curl http://localhost:5017/health

# Binary prediction (will convert?)
curl -X POST http://localhost:5017/predict \
  -H "Content-Type: application/json" \
  -d '{
    "impression_count": 5000,
    "click_count": 250,
    "avg_bid": 1.5,
    "avg_quality_score": 7.5,
    "landing_page_score": 80.0,
    "device_type": 1,
    "traffic_source": 0,
    "day_of_week": 3,
    "hour_of_day": 14
  }'

# Forecast conversion rate
curl -X POST http://localhost:5017/forecast \
  -H "Content-Type: application/json" \
  -d '{"impression_count": 5000, "click_count": 250, "avg_bid": 1.5, ...}'
```

## 📈 Model Performance

| Metric            | Validation | Test   |
|-------------------|------------|--------|
| Regression RMSE   | ~0.025     | ~0.026 |
| Regression R²     | ~0.85      | ~0.84  |
| Classification Accuracy | ~0.91 | ~0.90 |
| Classification F1 | ~0.75      | ~0.74  |
| AUC-ROC           | ~0.94      | ~0.93  |

*Results may vary slightly due to synthetic data generation randomness.*

## 🏗️ Architecture

```
ab-testing-converter-predictor/
├── server.py          # Flask API server (port 5017)
├── train.py           # Standalone training script
├── demo.py            # End-to-end pipeline demo
├── requirements.txt   # Python dependencies
├── README.md
├── .gitignore
├── data/
│   └── ab_test_data.csv  (auto-generated if missing)
├── models/
│   ├── abtest_rate_model.pkl    (regression)
│   └── abtest_binary_model.pkl  (classification)
└── src/
    ├── loader.py    # Data loading & synthetic generation
    ├── models.py    # Dual LightGBM model wrapper
    └── pipeline.py  # End-to-end pipeline orchestration
```

## 🔌 API Reference

### `GET /health`
Returns service health status.

### `POST /predict`
Binary classification: predicts whether an experiment will convert.

### `POST /forecast`
Regression: forecasts the expected conversion rate (0–1).

### `POST /batch_predict`
Batch predictions for multiple records.

## 📝 License

MIT
