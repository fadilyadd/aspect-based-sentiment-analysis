"""Demo for Customer Churn (Telecom)."""
from src.pipeline import train_and_evaluate, predict
from src.loader import FEATURE_COLS

if __name__ == '__main__':
    print("Training and evaluating...")
    model = train_and_evaluate()

    sample = [12, 70.5, 846, 1, 1, 0, 0, 2]
    result = predict(model, sample)
    print(f"Sample prediction: {result}")
    print("DEMO PASS")
