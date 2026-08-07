"""Training pipeline for image quality assessment."""
import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.loader import load_data
from src.models import create_random_forest


def get_feature_cols():
    return ["sharpness", "contrast", "brightness", "colorfulness", "noise_level", "resolution"]


def train():
    df = load_data(seed=42)
    X = df[get_feature_cols()].values
    y = df["quality_score"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = create_random_forest()
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("=== Random Forest Regressor ===")
    print(f"  MAE:  {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")

    out = "models"
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/random_forest_model.pkl", "wb") as f:
        pickle.dump({"model": rf, "feature_cols": get_feature_cols()}, f)

    print(f"\nModel saved to {out}/")
    return rf


if __name__ == "__main__":
    train()
