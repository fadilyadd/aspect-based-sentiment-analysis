# SPEC.md — Skin Lesion Classification

## 1. Project Overview
- **Name**: Skin Lesion Classification
- **Type**: Multiclass Classification ML fullstack project
- **Summary**: Classifies skin lesions as benign/malignant/premalignant based on clinical features using SVM and RandomForest.
- **Target Users**: Dermatology researchers, clinicians

## 2. Data
- 500 synthetic samples, seed=42
- Features: asymmetry_score, border_irregularity, color_variation, diameter, evolution
- Target: lesion_type (benign/malignant/premalignant)

## 3. ML Pipeline
- Models: SVM, RandomForestClassifier
- Metrics: Accuracy, classification report
- Train/test split: 80/20
- Preprocessing: StandardScaler

## 4. API
- Port: 6023
- POST /predict — JSON input → predicted lesion type
- GET /health — health check

## 5. Files
- demo.py, server.py, train.py
- src/{__init__,loader,models,pipeline}.py
- models/ (trained artifacts)
- README.md, requirements.txt, LICENSE, .gitignore, SPEC.md
