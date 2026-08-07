# SPEC: Banknote Authentication

## Problem
Binary classification: detect fake (1) vs real (0) banknotes.

## Data
- Synthetic: 1372 samples, 4 features
- Features: variance, skewness, curtosis, entropy (of wavelet-transformed image)
- Real data: UCI Banknote Authentication dataset

## Model
- Algorithm: LogisticRegression + RandomForest (ensemble via VotingClassifier)
- Preprocessing: StandardScaler
- Metrics: ROC-AUC

## Output
- Class: 0=Real, 1=Fake

## Port
- 6004
