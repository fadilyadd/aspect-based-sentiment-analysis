import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression, Ridge
from src.loader import load_data, get_features_target, get_categorical_cols, get_numerical_cols
from src.models import save_model
from src.pipeline import build_preprocessor, build_pipeline


def main():
    print("=== Insurance Premium Prediction — Training ===")
    df = load_data()
    print(f"Loaded {len(df)} samples")

    X_train, X_test, y_train, y_test = get_features_target(df)

    num_cols = get_numerical_cols()
    cat_cols = get_categorical_cols()
    preprocessor = build_preprocessor(num_cols, cat_cols)

    os.makedirs("models", exist_ok=True)

    # LinearRegression
    lr_pipe = build_pipeline(preprocessor, LinearRegression())
    lr_pipe.fit(X_train, y_train)
    save_model(lr_pipe, "models/linear_regression.pkl")
    y_pred_lr = lr_pipe.predict(X_test)
    print(f"\nLinearRegression — MAE: {mean_absolute_error(y_test, y_pred_lr):.2f}, "
          f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_lr)):.2f}, "
          f"R2: {r2_score(y_test, y_pred_lr):.4f}")

    # Ridge
    ridge_pipe = build_pipeline(preprocessor, Ridge(alpha=1.0))
    ridge_pipe.fit(X_train, y_train)
    save_model(ridge_pipe, "models/ridge.pkl")
    y_pred_ridge = ridge_pipe.predict(X_test)
    print(f"Ridge          — MAE: {mean_absolute_error(y_test, y_pred_ridge):.2f}, "
          f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_ridge)):.2f}, "
          f"R2: {r2_score(y_test, y_pred_ridge):.4f}")
    print("\nModels saved to models/")


if __name__ == "__main__":
    main()
