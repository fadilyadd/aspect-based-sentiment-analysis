"""Demo: car-price-prediction — verify model loads and predicts."""
import joblib
import os

def main():
    model_path = "models/random_forest.pkl"
    if not os.path.exists(model_path):
        print("FAIL: Model not found. Run train.py first.")
        return False

    model = joblib.load(model_path)
    import pandas as pd
    sample = pd.DataFrame([{
        "year": 2020, "mileage": 30000, "engine_size": 2.0,
        "horsepower": 150, "fuel_type": "petrol",
        "gearbox": "automatic", "brand": "toyota"
    }])
    pred = model.predict(sample)[0]
    print(f"Sample prediction: year=2020, mileage=30000, engine_size=2.0, hp=150")
    print(f"Predicted price: {pred:.2f}")
    assert pred > 0, "Prediction should be positive"
    print("PASS")
    return True

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ok = main()
    exit(0 if ok else 1)
