"""Demo for Crop Recommendation."""
from src.pipeline import train_and_evaluate, load_models, predict
from src.loader import FEATURE_COLS, CROP_TYPES

if __name__ == '__main__':
    print("Training and evaluating...")
    model, le = train_and_evaluate()

    sample = [80, 45, 40, 25, 70, 6.5, 150]
    result = predict(model, le, sample)
    print(f"Sample prediction: {result}")
    print("DEMO PASS")
