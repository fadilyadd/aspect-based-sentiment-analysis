"""Training pipeline for Real Estate Price Prediction."""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.loader import load_data
from src.models import RealEstatePriceModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np


class Pipeline:
    """ML pipeline for real estate price prediction."""

    def __init__(self):
        self.model = RealEstatePriceModel()
        self.metrics = None

    def run(self):
        """Run full training pipeline."""
        print("=" * 60)
        print("Real Estate Price Prediction Pipeline")
        print("=" * 60)

        # Load data
        print("\n[1/4] Loading data...")
        X, y, feature_names = load_data()
        print(f"  Dataset: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"  Price range: ${y.min():,} - ${y.max():,}")
        print(f"  Mean price: ${y.mean():,.0f}")

        # Train model
        print("\n[2/4] Training LightGBM regression model...")
        self.model.train(X, y, feature_names)
        print("  Training complete.")

        # Evaluate
        print("\n[3/4] Evaluating model...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        y_pred = self.model.predict(X_test)

        metrics = {
            'r2': r2_score(y_test, y_pred),
            'mae': mean_absolute_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mape': np.mean(np.abs((y_test - y_pred) / y_test)) * 100,
        }

        self.metrics = metrics
        print(f"\n  R2 Score:    {metrics['r2']:.4f}")
        print(f"  MAE:         ${metrics['mae']:,.0f}")
        print(f"  RMSE:        ${metrics['rmse']:,.0f}")
        print(f"  MAPE:        {metrics['mape']:.2f}%")

        # Save model
        print("\n[4/4] Saving model...")
        model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'real_estate_price.pkl')
        self.model.save(model_path)
        print(f"  Saved to: {model_path}")

        print("\n" + "=" * 60)
        print("Pipeline complete!")
        print("=" * 60)

        return {
            'metrics': metrics,
            'stats': {
                'n_samples': int(X.shape[0]),
                'n_features': int(X.shape[1]),
                'n_train': int(X_train.shape[0]),
                'n_test': int(X_test.shape[0]),
                'mean_price': float(y.mean()),
            }
        }
