"""LightGBM models for A/B testing converter prediction."""
import os
import numpy as np
import joblib
import lightgbm as lgb
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)


class ABTestModel:
    """Dual LightGBM model for A/B test conversion: regression + binary classification."""

    def __init__(self, model_dir: str = "models", random_state: int = 42):
        self.model_dir = model_dir
        self.random_state = random_state
        self.model_rate = None   # Regression: predicts conversion_rate
        self.model_binary = None  # Classification: predicts is_converting
        self.metrics = {}

    def train(self, X_train, X_val, y_train_rate, y_val_rate,
              y_train_bin, y_val_bin, feature_names: list = None):
        """Train both regression and classification models."""
        # --- Regression model ---
        reg_params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "num_leaves": 63,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
            "n_estimators": 500,
            "random_state": self.random_state,
        }

        self.model_rate = lgb.LGBMRegressor(**reg_params)
        self.model_rate.fit(
            X_train, y_train_rate,
            eval_set=[(X_val, y_val_rate)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )

        # --- Classification model ---
        cls_params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "boosting_type": "gbdt",
            "num_leaves": 63,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
            "n_estimators": 500,
            "random_state": self.random_state,
            "is_unbalance": True,
        }

        self.model_binary = lgb.LGBMClassifier(**cls_params)
        self.model_binary.fit(
            X_train, y_train_bin,
            eval_set=[(X_val, y_val_bin)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )

        # Evaluate
        val_pred_rate = self.model_rate.predict(X_val)
        val_pred_bin = self.model_binary.predict(X_val)
        val_prob_bin = self.model_binary.predict_proba(X_val)[:, 1]

        self.metrics = {
            # Regression
            "reg_rmse": float(np.sqrt(mean_squared_error(y_val_rate, val_pred_rate))),
            "reg_mae": float(mean_absolute_error(y_val_rate, val_pred_rate)),
            "reg_r2": float(r2_score(y_val_rate, val_pred_rate)),
            # Classification
            "cls_accuracy": float(accuracy_score(y_val_bin, val_pred_bin)),
            "cls_precision": float(precision_score(y_val_bin, val_pred_bin, zero_division=0)),
            "cls_recall": float(recall_score(y_val_bin, val_pred_bin, zero_division=0)),
            "cls_f1": float(f1_score(y_val_bin, val_pred_bin, zero_division=0)),
            "cls_auc": float(roc_auc_score(y_val_bin, val_prob_bin)),
        }
        return self.metrics

    def predict_rate(self, X):
        """Predict conversion rate (regression)."""
        if self.model_rate is None:
            raise ValueError("Model not trained or loaded.")
        return self.model_rate.predict(X)

    def predict_binary(self, X):
        """Predict is_converting (classification)."""
        if self.model_binary is None:
            raise ValueError("Model not trained or loaded.")
        return self.model_binary.predict(X)

    def predict_proba(self, X):
        """Predict conversion probability."""
        if self.model_binary is None:
            raise ValueError("Model not trained or loaded.")
        return self.model_binary.predict_proba(X)[:, 1]

    def save(self):
        """Save both models to disk."""
        os.makedirs(self.model_dir, exist_ok=True)
        joblib.dump(self.model_rate, os.path.join(self.model_dir, "abtest_rate_model.pkl"))
        joblib.dump(self.model_binary, os.path.join(self.model_dir, "abtest_binary_model.pkl"))
        print(f"Models saved to {self.model_dir}/")

    def load(self):
        """Load both models from disk."""
        rate_path = os.path.join(self.model_dir, "abtest_rate_model.pkl")
        bin_path = os.path.join(self.model_dir, "abtest_binary_model.pkl")
        if os.path.exists(rate_path) and os.path.exists(bin_path):
            self.model_rate = joblib.load(rate_path)
            self.model_binary = joblib.load(bin_path)
            print(f"Models loaded from {self.model_dir}/")
            return True
        return False
