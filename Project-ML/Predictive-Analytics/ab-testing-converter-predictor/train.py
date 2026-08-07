"""Training script for A/B testing converter predictor."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.loader import load_data
from src.models import ABTestModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)


def main():
    print("=" * 60)
    print("A/B Testing Converter Predictor — Model Training")
    print("=" * 60)

    # Load data
    X, y_rate, y_bin, feature_names = load_data(data_dir="data", n_samples=100000)
    print(f"Feature names: {feature_names}")
    print(f"Dataset shape: X={X.shape}")

    # Split
    X_train, X_test, y_rate_train, y_rate_test, y_bin_train, y_bin_test = train_test_split(
        X, y_rate, y_bin, test_size=0.2, random_state=42
    )
    X_tr, X_val, yr_tr, yr_val, yb_tr, yb_val = train_test_split(
        X_train, y_rate_train, y_bin_train, test_size=0.15, random_state=42
    )

    print(f"Train: {X_tr.shape[0]}, Validation: {X_val.shape[0]}, Test: {X_test.shape[0]}")

    # Train
    model = ABTestModel(model_dir="models")
    metrics = model.train(
        X_tr, X_val, yr_tr, yr_val, yb_tr, yb_val, feature_names
    )

    print("\nValidation Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # Test evaluation
    import numpy as np
    pred_rate = model.predict_rate(X_test)
    pred_bin = model.predict_binary(X_test)
    prob_bin = model.predict_proba(X_test)

    print("\nTest Metrics:")
    print(f"  test_reg_rmse: {np.sqrt(mean_squared_error(y_rate_test, pred_rate)):.4f}")
    print(f"  test_reg_mae:  {mean_absolute_error(y_rate_test, pred_rate):.4f}")
    print(f"  test_reg_r2:   {r2_score(y_rate_test, pred_rate):.4f}")
    print(f"  test_cls_accuracy: {accuracy_score(y_bin_test, pred_bin):.4f}")
    print(f"  test_cls_precision: {precision_score(y_bin_test, pred_bin, zero_division=0):.4f}")
    print(f"  test_cls_recall:   {recall_score(y_bin_test, pred_bin, zero_division=0):.4f}")
    print(f"  test_cls_f1:       {f1_score(y_bin_test, pred_bin, zero_division=0):.4f}")
    print(f"  test_cls_auc:      {roc_auc_score(y_bin_test, prob_bin):.4f}")

    # Save
    model.save()

    print("\nTraining complete!")
    return model


if __name__ == "__main__":
    main()
