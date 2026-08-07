"""Demo for Network Intrusion Anomaly Detection."""
from src.pipeline import train_and_evaluate, predict
from src.loader import FEATURE_COLS

if __name__ == '__main__':
    print("Training and evaluating...")
    model = train_and_evaluate()

    sample = [0, 1, 2, 500, 1000, 5, 0.8]
    result = predict(model, sample)
    print(f"Sample prediction: {result}")
    print("DEMO PASS")
