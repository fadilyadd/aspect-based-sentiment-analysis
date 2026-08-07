import os
import numpy as np
from sklearn.metrics import mean_absolute_error

from sklearn.ensemble import RandomForestRegressor
from src.loader import load_data, get_features_target, get_categorical_cols, get_numerical_cols
from src.models import save_model
from src.pipeline import build_preprocessor, build_pipeline


def main():
    print("=== Car Price Prediction — Training ===")
    df = load_data()
    print(f"Loaded {len(df)} samples")

    X_train, X_test, y_train, y_test = get_features_target(df)

    num_cols = get_numerical_cols()
    cat_cols = get_categorical_cols()
    preprocessor = build_preprocessor(num_cols, cat_cols)

    os.makedirs("models", exist_ok=True)

    rf_pipe = build_pipeline(preprocessor, RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    rf_pipe.fit(X_train, y_train)
    save_model(rf_pipe, "models/random_forest.pkl")
    y_pred = rf_pipe.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"RandomForest — MAE: {mae:.2f}")
    print("\nModel saved to models/random_forest.pkl")


if __name__ == "__main__":
    main()
