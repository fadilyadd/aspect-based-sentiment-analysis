"""Demo: portfolio-risk-prediction — verify model loads and predicts."""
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
        "stock1_return": 0.02, "stock2_return": -0.01, "stock3_return": 0.03,
        "portfolio_value": 100000, "beta": 1.2, "sharpe_ratio": 1.5, "volatility": 0.15
    }])
    pred = model.predict(sample)[0]
    print(f"Sample: returns=[0.02,-0.01,0.03], value=100000, beta=1.2, sharpe=1.5, vol=0.15")
    print(f"Predicted risk alert: {pred}")
    valid = ["high", "low"]
    assert pred in valid, f"Prediction should be one of {valid}"
    print("PASS")
    return True

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ok = main()
    exit(0 if ok else 1)
