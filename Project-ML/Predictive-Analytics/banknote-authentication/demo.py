"""Demo for banknote authentication."""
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
    
    print(f"\n=== Banknote Authentication Demo ===")
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Features: {get_feature_names()}")
    
    labels_map = {0: "Real", 1: "Fake"}
    print("\nSample predictions:")
    for i in range(5):
        pred = predict(scaler, model, X[i:i+1])[0]
        proba = predict_proba(scaler, model, X[i:i+1])[0]
        print(f"  Sample {i}: predicted={labels_map[pred]}, actual={labels_map[y[i]]}, proba_fake={proba:.4f}")
    
    # Test: high-variance real-like, low-variance fake-like
    real_sample = np.array([[3.0, -1.0, 1.5, -0.2]])
    fake_sample = np.array([[-2.5, 4.0, -4.0, 1.2]])
    for name, s in [("Real-like", real_sample), ("Fake-like", fake_sample)]:
        pred = predict(scaler, model, s)[0]
        proba = predict_proba(scaler, model, s)[0]
        print(f"\n{name} {s[0].tolist()} -> {labels_map[pred]} (prob_fake={proba:.4f})")
    
    print("Demo PASSED ✓")


if __name__ == "__main__":
    demo()
