"""Training pipeline for banknote authentication."""
import os
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
from .loader import load_data, get_feature_names
from .models import build_pipeline, predict, predict_proba


def train():
    print("Loading data...")
    X, y = load_data()
    print(f"Data shape: {X.shape}")
    print(f"Features: {get_feature_names()}")
    print(f"Class distribution: Real={sum(y==0)}, Fake={sum(y==1)}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("\nBuilding pipeline...")
    scaler, model = build_pipeline()
    
    print("Scaling data...")
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Training ensemble (LogisticRegression + RandomForest)...")
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = predict(scaler, model, X_test)
    y_proba = predict_proba(scaler, model, X_test)
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    print(f"\nTest Accuracy: {acc:.4f}")
    print(f"ROC-AUC: {auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Real", "Fake"]))
    
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(model, "models/model.pkl")
    print("Model saved to models/")
    
    return scaler, model


if __name__ == "__main__":
    train()
