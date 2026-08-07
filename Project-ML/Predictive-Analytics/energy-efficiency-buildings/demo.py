"""Demo for Energy Efficiency Buildings."""
from src.pipeline import train_and_evaluate, predict
from src.loader import FEATURE_COLS

if __name__ == '__main__':
    print("Training and evaluating...")
    model = train_and_evaluate()

    sample = [0.75, 750, 350, 110, 3.5, 2, 0.3, 1]
    result = predict(model, sample)
    print(f"Sample prediction: Heating={result['heating_load']:.2f}, Cooling={result['cooling_load']:.2f}")
    print("DEMO PASS")
