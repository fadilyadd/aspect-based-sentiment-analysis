"""Demo: skin-lesion-classification — verify model loads and predicts."""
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
        "asymmetry_score": 0.2, "border_irregularity": 0.3,
        "color_variation": 0.1, "diameter": 5.0, "evolution": 0
    }])
    pred = model.predict(sample)[0]
    print(f"Sample: asymmetry=0.2, border=0.3, color_var=0.1, diameter=5.0, evolution=0")
    print(f"Predicted lesion type: {pred}")
    valid = ["benign", "malignant", "premalignant"]
    assert pred in valid, f"Prediction should be one of {valid}"
    print("PASS")
    return True

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ok = main()
    exit(0 if ok else 1)
