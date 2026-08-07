"""Training pipeline for demand forecasting."""
import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from src.loader import load_data
from src.models import create_linear_regression, create_random_forest


def get_feature_cols():
    return ["store_id", "day_of_week", "month", "is_holiday", "promotion", "competitor_price"]


def mape(y_true, y_pred):
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def train():
    df = load_data(seed=42)
    X = df[get_feature_cols()].values
    y = df["sales"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Linear Regression
    lr = create_linear_regression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    print("=== Linear Regression ===")
    print(f"  MAE:   {mean_absolute_error(y_test, lr_pred):.4f}")
    print(f"  MAPE:  {mape(y_test, lr_pred):.2f}%")

    # Random Forest
    rf = create_random_forest()
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    print("=== Random Forest ===")
    print(f"  MAE:   {mean_absolute_error(y_test, rf_pred):.4f}")
    print(f"  MAPE:  {mape(y_test, rf_pred):.2f}%")

    out = "models"
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/linear_regression_model.pkl", "wb") as f:
        pickle.dump({"model": lr, "feature_cols": get_feature_cols()}, f)
    with open(f"{out}/random_forest_model.pkl", "wb") as f:
        pickle.dump({"model": rf, "feature_cols": get_feature_cols()}, f)

    print(f"\nModels saved to {out}/")
    return lr, rf


if __name__ == "__main__":
    train()
