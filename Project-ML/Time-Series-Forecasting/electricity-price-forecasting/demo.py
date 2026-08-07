"""Demo for Electricity Price Forecasting."""
from src.pipeline import train_and_evaluate, predict
from src.loader import FEATURE_COLS

if __name__ == '__main__':
    print("Training and evaluating...")
    model = train_and_evaluate()

    sample = [14, 3, 6, 28, 65, 4500]
    result = predict(model, sample)
    print(f"Sample prediction: ${result:.2f}")
    print("DEMO PASS")
