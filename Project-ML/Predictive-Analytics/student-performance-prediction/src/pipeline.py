"""Training pipeline for student performance prediction."""
import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from src.loader import load_data
from src.models import create_decision_tree, create_random_forest


def get_feature_cols():
    return ["study_hours", "sleep_hours", "attendance", "previous_grades",
            "parental_education", "internet_access", "extracurricular"]


def train():
    df = load_data(seed=42)
    X = df[get_feature_cols()].values
    y = df["pass"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Decision Tree
    dt = create_decision_tree()
    dt.fit(X_train, y_train)
    dt_pred = dt.predict(X_test)
    print("=== Decision Tree ===")
    print(f"  Accuracy: {accuracy_score(y_test, dt_pred):.4f}")
    print(f"  F1:       {f1_score(y_test, dt_pred):.4f}")

    # Random Forest
    rf = create_random_forest()
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    print("=== Random Forest ===")
    print(f"  Accuracy: {accuracy_score(y_test, rf_pred):.4f}")
    print(f"  F1:       {f1_score(y_test, rf_pred):.4f}")

    out = "models"
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/decision_tree_model.pkl", "wb") as f:
        pickle.dump({"model": dt, "feature_cols": get_feature_cols()}, f)
    with open(f"{out}/random_forest_model.pkl", "wb") as f:
        pickle.dump({"model": rf, "feature_cols": get_feature_cols()}, f)

    print(f"\nModels saved to {out}/")
    return dt, rf


if __name__ == "__main__":
    train()
