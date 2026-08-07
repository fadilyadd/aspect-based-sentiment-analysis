"""Training script for energy consumption forecasting model."""
import os
import sys

# Ensure src is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.loader import load_data
from src.models import EnergyModel
from sklearn.model_selection import train_test_split


def main():
    print("=" * 60)
    print("Energy Consumption Forecasting — Model Training")
    print("=" * 60)

    # Load data
    X, y, feature_names = load_data(data_dir="data", n_samples=50000)
    print(f"Feature names: {feature_names}")
    print(f"Dataset shape: X={X.shape}, y={y.shape}")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42
    )

    print(f"Train: {X_tr.shape[0]}, Validation: {X_val.shape[0]}, Test: {X_test.shape[0]}")

    # Train
    model = EnergyModel(model_path="models/energy_model.pkl")
    metrics = model.train(X_tr, X_val, y_tr, y_val, feature_names)

    print("\nValidation Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # Final test evaluation
    import numpy as np
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    y_pred = model.predict(X_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    test_mae = mean_absolute_error(y_test, y_pred)
    test_r2 = r2_score(y_test, y_pred)

    print("\nTest Metrics:")
    print(f"  test_rmse: {test_rmse:.4f}")
    print(f"  test_mae:  {test_mae:.4f}")
    print(f"  test_r2:   {test_r2:.4f}")

    # Save
    model.save()

    print("\nTraining complete!")
    print(f"Model saved to: {model.model_path}")
    return model


if __name__ == "__main__":
    main()
