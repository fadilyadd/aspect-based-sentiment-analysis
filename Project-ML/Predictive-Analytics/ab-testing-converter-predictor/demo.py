"""Demo script for A/B testing converter predictor."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import Pipeline
from src.models import ABTestModel
import numpy as np


def main():
    print("=" * 60)
    print("A/B Testing Converter Predictor — Demo")
    print("=" * 60)

    pipeline = Pipeline(data_dir="data", models_dir="models", n_samples=100000)
    metrics = pipeline.run()

    # Load model for inference demo
    model = ABTestModel(model_dir="models")
    model.load()

    print("\n" + "=" * 60)
    print("Sample Predictions")
    print("=" * 60)
    print(f"{'#':<5} {'True Rate':<12} {'Pred Rate':<12} {'True Bin':<10} {'Pred Bin':<10} {'Prob':<8}")
    print("-" * 60)

    for i in range(min(10, len(pipeline.y_test_rate))):
        true_rate = pipeline.y_test_rate[i]
        pred_rate = model.predict_rate(pipeline.X_test[i:i+1])[0]
        true_bin = pipeline.y_test_bin[i]
        pred_bin = model.predict_binary(pipeline.X_test[i:i+1])[0]
        prob = model.predict_proba(pipeline.X_test[i:i+1])[0]
        print(f"{i+1:<5} {true_rate:<12.4f} {pred_rate:<12.4f} {true_bin:<10} {pred_bin:<10} {prob:<8.4f}")

    print(f"\nRegression R²  (test): {metrics['test_reg_r2']:.4f}")
    print(f"Regression RMSE (test): {metrics['test_reg_rmse']:.4f}")
    print(f"Accuracy       (test): {metrics['test_cls_accuracy']:.4f}")
    print(f"F1 Score       (test): {metrics['test_cls_f1']:.4f}")
    print(f"AUC-ROC        (test): {metrics['test_cls_auc']:.4f}")

    print("\nDemo complete!")


if __name__ == "__main__":
    main()
