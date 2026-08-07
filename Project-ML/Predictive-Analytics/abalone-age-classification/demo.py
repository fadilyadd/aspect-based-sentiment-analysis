"""Demo for abalone age classification."""
import os
import numpy as np
import joblib
from src.loader import load_data, get_feature_names
from src.models import predict, predict_proba


def demo():
    os.makedirs("models", exist_ok=True)
    
    if not os.path.exists("models/model.pkl"):
        print("Training model first...")
        from src.pipeline import train
        train()
    
    scaler = joblib.load("models/scaler.pkl")
    model = joblib.load("models/model.pkl")
    
    X, y = load_data()
    
    print(f"\n=== Abalone Age Classification Demo ===")
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Features: {get_feature_names()}")
    print(f"Classes: Young(0), Mature(1), Old(2)")
    
    labels_map = {0: "Young", 1: "Mature", 2: "Old"}
    print("\nSample predictions:")
    for i in range(5):
        pred = predict(scaler, model, X[i:i+1])[0]
        proba = predict_proba(scaler, model, X[i:i+1])[0]
        print(f"  Sample {i}: predicted={labels_map[pred]}, actual={labels_map[y[i]]}, proba={proba.round(3).tolist()}")
    
    # Test prediction
    sample = np.array([[1, 0.5, 0.4, 0.15, 0.8, 0.35, 0.1, 0.15]])  # Female abalone
    pred = predict(scaler, model, sample)[0]
    proba = predict_proba(scaler, model, sample)[0]
    print(f"\nSample input {sample[0].tolist()} -> {labels_map[pred]} (proba={proba.round(3).tolist()})")
    print("Demo PASSED ✓")


if __name__ == "__main__":
    demo()
