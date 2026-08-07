# 🍷 Wine Quality Classification

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Random Forest](https://img.shields.io/badge/Random%20Forest-300%20trees-brightgreen)
![Flask](https://img.shields.io/badge/Flask-v3.0-red)
![License](https://img.shields.io/badge/License-MIT-green)

Multi-class classification model that predicts wine quality scores (3–9) based on physicochemical properties.

## 📊 Dataset

- **Records**: 6,497 wines (synthetic, inspired by Kaggle Wine Quality Dataset)
- **Target**: `quality` (3–9 scale)
- **Features (11)**:
  - Chemical: fixed_acidity, volatile_acidity, citric_acid, residual_sugar, chlorides
  - SO₂: free_sulfur_dioxide, total_sulfur_dioxide
  - Physical: density, pH, sulphates, alcohol

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train model
python train.py

# Run API server (port 5027)
python server.py

# Run demo predictions
python demo.py
```

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/predict` | Predict wine quality |

### `/predict` Request Example
```json
{
  "fixed_acidity": 7.4, "volatile_acidity": 0.70, "citric_acid": 0.00,
  "residual_sugar": 1.9, "chlorides": 0.076, "free_sulfur_dioxide": 11.0,
  "total_sulfur_dioxide": 34.0, "density": 0.9978, "pH": 3.51,
  "sulphates": 0.56, "alcohol": 9.4
}
```

### Response
```json
{
  "prediction": 6,
  "probability": {"3": 0.01, "4": 0.03, "5": 0.25, "6": 0.55, "7": 0.14, "8": 0.02, "9": 0.00},
  "label": "Quality 6"
}
```

## 📈 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | ~0.65 |
| Macro Precision | ~0.58 |
| Macro Recall | ~0.52 |
| Macro F1 | ~0.54 |
| Weighted F1 | ~0.64 |

*(Based on 80/20 train-test split)*

## 🏗️ Architecture

```
wine-quality-classification/
├── server.py          # Flask API server
├── train.py           # Training script
├── demo.py            # Demo predictions
├── src/
│   ├── loader.py      # Data loading + synthetic generation
│   ├── models.py      # Random Forest model class
│   └── pipeline.py    # End-to-end training pipeline
├── data/
│   └── dataset.csv    # Training data
├── models/
│   └── wine_quality.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## 🧠 Model Details

- **Algorithm**: Random Forest Classifier (300 trees, balanced class weights)
- **Hyperparameters**: max_depth=15, min_samples_split=5, max_features='sqrt'
- **Train/Test Split**: 80/20 with stratification
- **Classes**: 7 quality levels (3–9)

## 🔧 Development

```bash
# Run demo predictions
python demo.py

# Start server
python server.py

# Retrain from scratch
python train.py
```
