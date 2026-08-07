"""LightGBM model for Real Estate Price Prediction."""
import os
import joblib
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split


class RealEstatePriceModel:
    """LightGBM regressor for real estate prices."""

    def __init__(self):
        self.model = None
        self.feature_names = None

    def train(self, X, y, feature_names=None):
        """Train LightGBM regressor."""
        self.feature_names = feature_names
        
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        self.model = lgb.LGBMRegressor(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        )

        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
        )

        return self.model

    def predict(self, X):
        """Predict property prices."""
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        return self.model.predict(X)

    def save(self, path):
        """Save model to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            'model': self.model,
            'feature_names': self.feature_names,
        }, path)

    def load(self, path):
        """Load model from disk."""
        data = joblib.load(path)
        self.model = data['model']
        self.feature_names = data['feature_names']
