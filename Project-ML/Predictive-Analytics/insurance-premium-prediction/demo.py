"""Demo: insurance-premium-prediction — verify model loads and predicts."""
import joblib
import os

def main():
    model_path = "models/ridge.pkl"
    if not os.path.exists(model_path):
        print("FAIL: Model not found. Run train.py first.")
        return False

    model = joblib.load(model_path)
    import pandas as pd
    sample = pd.DataFrame([{
        "age": 30, "sex": "male", "bmi": 25.0, "children": 1,
        "smoker": "no", "region": "northeast"
    }])
    pred = model.predict(sample)[0]
    print(f"Sample prediction: age=30, sex=male, bmi=25, children=1, smoker=no, region=northeast")
    print(f"Predicted charges: {pred:.2f}")
    assert pred > 0, "Prediction should be positive"
    print("PASS")
    return True

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ok = main()
    exit(0 if ok else 1)
