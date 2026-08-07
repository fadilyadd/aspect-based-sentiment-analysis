"""Demo: music-mood-classification — verify model loads and predicts."""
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
        "tempo": 120, "energy": 0.8, "loudness": -5, "valence": 0.7,
        "danceability": 0.6, "acousticness": 0.1, "instrumentalness": 0.0,
        "speechiness": 0.05
    }])
    pred = model.predict(sample)[0]
    print(f"Sample: tempo=120, energy=0.8, valence=0.7, danceability=0.6")
    print(f"Predicted mood: {pred}")
    valid = ["happy", "sad", "angry", "relaxed", "anxious"]
    assert pred in valid, f"Prediction should be one of {valid}"
    print("PASS")
    return True

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ok = main()
    exit(0 if ok else 1)
