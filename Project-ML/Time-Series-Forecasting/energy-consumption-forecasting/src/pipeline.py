"""Pipeline for energy consumption forecasting."""
import os
from src.loader import load_data
from src.models import EnergyModel
from sklearn.model_selection import train_test_split


class Pipeline:
    """End-to-end pipeline for energy consumption forecasting."""

    def __init__(self, data_dir: str = "data", models_dir: str = "models", n_samples: int = 50000):
        self.data_dir = data_dir
        self.models_dir = models_dir
        self.n_samples = n_samples
        self.model = EnergyModel()
        self.X_test = None
        self.y_test = None
        self.feature_names = None

    def run(self):
        """Run the full pipeline: load data, train, evaluate."""
        # Load data
        X, y, feature_names = load_data(self.data_dir, n_samples=self.n_samples)
        self.feature_names = feature_names

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=0.15, random_state=42
        )

        # Train
        print("\nTraining LightGBM model...")
        metrics = self.model.train(X_tr, X_val, y_tr, y_val, feature_names)

        # Test set evaluation
        y_pred = self.model.predict(X_test)
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        test_metrics = {
            "test_rmse": float(mean_squared_error(y_test, y_pred)) ** 0.5,
            "test_mae": float(mean_absolute_error(y_test, y_pred)),
            "test_r2": float(r2_score(y_test, y_pred)),
        }

        print("\nValidation Metrics:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

        print("\nTest Metrics:")
        for k, v in test_metrics.items():
            print(f"  {k}: {v:.4f}")

        self.X_test = X_test
        self.y_test = y_test
        self.model.save()

        return {**metrics, **test_metrics}
