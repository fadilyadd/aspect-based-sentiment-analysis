"""LightGBM regression model for energy consumption forecasting."""
import os
import numpy as np
import joblib
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


class EnergyModel:
    """LightGBM regressor for predicting global active power consumption."""

    def __init__(self, model_path: str = "models/energy_model.pkl", random_state: int = 42):
        self.model_path = model_path
        self.random_state = random_state
        self.model = None
        self.metrics = {}

    def train(self, X_train, X_val, y_train, y_val, feature_names: list = None):
        """Train a LightGBM regression model."""
        params = {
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

        self.model = lgb.LGBMRegressor(**params)
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )

        # Evaluate
        y_pred = self.model.predict(X_val)
        self.metrics = {
            "rmse": np.sqrt(mean_squared_error(y_val, y_pred)),
            "mae": mean_absolute_error(y_val, y_pred),
            "r2": r2_score(y_val, y_pred),
        }
        return self.metrics

    def predict(self, X):
        """Predict power consumption."""
        if self.model is None:
            raise ValueError("Model not trained or loaded.")
        return self.model.predict(X)

    def save(self):
        """Save model to disk."""
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump(self.model, self.model_path)
        print(f"Model saved to {self.model_path}")

    def load(self):
        """Load model from disk."""
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)
            print(f"Model loaded from {self.model_path}")
            return True
        return False
