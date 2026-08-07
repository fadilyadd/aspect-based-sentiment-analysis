"""Pipeline for A/B testing converter prediction."""
import os
from src.loader import load_data
from src.models import ABTestModel
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)


class Pipeline:
    """End-to-end pipeline for A/B test conversion prediction."""

    def __init__(self, data_dir: str = "data", models_dir: str = "models", n_samples: int = 100000):
        self.data_dir = data_dir
        self.models_dir = models_dir
        self.n_samples = n_samples
        self.model = ABTestModel(model_dir=models_dir)
        self.X_test = None
        self.y_test_rate = None
        self.y_test_bin = None
        self.feature_names = None

    def run(self):
        """Run the full pipeline: load data, train, evaluate."""
        # Load data
        X, y_rate, y_bin, feature_names = load_data(self.data_dir, n_samples=self.n_samples)
        self.feature_names = feature_names

        # Split
        X_train, X_test, y_rate_train, y_rate_test, y_bin_train, y_bin_test = train_test_split(
            X, y_rate, y_bin, test_size=0.2, random_state=42
        )
        X_tr, X_val, yr_tr, yr_val, yb_tr, yb_val = train_test_split(
            X_train, y_rate_train, y_bin_train, test_size=0.15, random_state=42
        )

        # Train
        print("\nTraining A/B test models (regression + classification)...")
        metrics = self.model.train(
            X_tr, X_val, yr_tr, yr_val, yb_tr, yb_val, feature_names
        )

        # Test evaluation
        pred_rate = self.model.predict_rate(X_test)
        pred_bin = self.model.predict_binary(X_test)
        prob_bin = self.model.predict_proba(X_test)

        test_metrics = {
            "test_reg_rmse": float(np.sqrt(mean_squared_error(y_rate_test, pred_rate))),
            "test_reg_mae": float(mean_absolute_error(y_rate_test, pred_rate)),
            "test_reg_r2": float(r2_score(y_rate_test, pred_rate)),
            "test_cls_accuracy": float(accuracy_score(y_bin_test, pred_bin)),
            "test_cls_precision": float(precision_score(y_bin_test, pred_bin, zero_division=0)),
            "test_cls_recall": float(recall_score(y_bin_test, pred_bin, zero_division=0)),
            "test_cls_f1": float(f1_score(y_bin_test, pred_bin, zero_division=0)),
            "test_cls_auc": float(roc_auc_score(y_bin_test, prob_bin)),
        }

        print("\nValidation Metrics:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

        print("\nTest Metrics:")
        for k, v in test_metrics.items():
            print(f"  {k}: {v:.4f}")

        self.X_test = X_test
        self.y_test_rate = y_rate_test
        self.y_test_bin = y_bin_test
        self.model.save()

        return {**metrics, **test_metrics}
