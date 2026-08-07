# 🛒 Online Shopping Intent Predictor

![Python](https://img.shields.io/badge/Python-3.11-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-v4.3-brightgreen)
![Flask](https://img.shields.io/badge/Flask-v3.0-red)
![License](https://img.shields.io/badge/License-MIT-green)

Binary classification model that predicts whether an online shopper will complete a purchase based on session behavior features.

## 📊 Dataset

- **Records**: 12,330 sessions (synthetic, UCI Online Shoppers Purchasing Intention inspired)
- **Target**: `Revenue` (0 = No Purchase, 1 = Purchase)
- **Features (17)**:
  - Page metrics: Administrative, Administrative_Duration, Informational, Informational_Duration, ProductRelated, ProductRelated_Duration
  - Engagement: BounceRates, ExitRates, PageValues
  - Context: SpecialDay, Month, OperatingSystems, Browser, Region, TrafficType
  - Visitor: VisitorType, Weekend

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train model
python train.py

# Run API server (port 5026)
python server.py

# Run demo predictions
python demo.py
```

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/predict` | Predict purchase intent |

### `/predict` Request Example
```json
{
  "Administrative": 5, "Administrative_Duration": 120.5,
  "Informational": 2, "Informational_Duration": 30.0,
  "ProductRelated": 25, "ProductRelated_Duration": 600.0,
  "BounceRates": 0.02, "ExitRates": 0.05, "PageValues": 15.3,
  "SpecialDay": 0.0, "Month": 6, "OperatingSystems": 2,
  "Browser": 4, "Region": 3, "TrafficType": 2,
  "Weekend": 1, "VisitorType_Returning": 1, "VisitorType_New": 0
}
```

### Response
```json
{"prediction": 1, "probability": 0.8234, "label": "Purchase"}
```

## 📈 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | ~0.90 |
| Precision | ~0.88 |
| Recall | ~0.70 |
| F1 Score | ~0.78 |
| ROC AUC | ~0.94 |

*(Based on 80/20 train-test split)*

## 🏗️ Architecture

```
online-shopping-intent-predictor/
├── server.py          # Flask API server
├── train.py           # Training script
├── demo.py            # Demo predictions
├── src/
│   ├── loader.py      # Data loading + synthetic generation
│   ├── models.py      # LightGBM model class
│   └── pipeline.py    # End-to-end training pipeline
├── data/
│   └── dataset.csv    # Training data
├── models/
│   └── shopping_intent.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## 🧠 Model Details

- **Algorithm**: LightGBM Classifier
- **Hyperparameters**: 200 trees, learning_rate=0.05, max_depth=6, num_leaves=31
- **Train/Test Split**: 80/20 with stratification
- **Features**: 17 numeric/categorical features

## 🔧 Development

```bash
# Run tests / demo
python demo.py

# Start server
python server.py

# Retrain from scratch
python train.py
```
