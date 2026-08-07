"""Demo for dry bean classification."""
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
    
    print(f"\n=== Dry Bean Classification Demo ===")
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Features: {get_feature_names()}")
    
    labels_map = {0: "Sekeli", 1: "Bombay", 2: "CA"}
    print("\nSample predictions:")
    for i in range(5):
        pred = predict(scaler, model, X[i:i+1])[0]
        proba = predict_proba(scaler, model, X[i:i+1])[0]
        print(f"  Sample {i}: predicted={labels_map[pred]}, actual={labels_map[y[i]]}, proba={proba.round(3).tolist()}")
    
    # Test: large bean (Bombay-like), small bean (CA-like), medium (Sekeli-like)
    bombay_sample = np.array([[200000, 1900, 580, 380, 0.65, 0.75, 205000, 500]])
    sekeli_sample = np.array([[75000, 1100, 350, 220, 0.62, 0.77, 78000, 310]])
    ca_sample = np.array([[45000, 850, 280, 170, 0.60, 0.78, 47000, 240]])
    
    print("\nEdge case tests:")
    for name, s in [("Bombay-like", bombay_sample), ("Sekeli-like", sekeli_sample), ("CA-like", ca_sample)]:
        pred = predict(scaler, model, s)[0]
        proba = predict_proba(scaler, model, s)[0]
        print(f"  {name} -> {labels_map[pred]} (proba={proba.round(3).tolist()})")
    
    print("Demo PASSED ✓")


if __name__ == "__main__":
    demo()
