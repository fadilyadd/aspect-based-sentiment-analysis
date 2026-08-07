"""
Drug Consumption Classification — Training Script
Trains Random Forest model and saves to models/drug_classifier.pkl
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.loader import load_data
from src.models import DrugConsumptionModel


def main():
    print("=" * 60)
    print("Drug Consumption Classification — Training")
    print("=" * 60)

    # Load data
    print("\n[1/3] Loading data...")
    X, y, feature_names = load_data()
    print(f"  Loaded {X.shape[0]} samples, {X.shape[1]} features")
    print(f"  Features: {feature_names}")
    unique, counts = __import__('numpy').unique(y, return_counts=True)
    print(f"  Class distribution: {dict(zip(unique, counts))}")

    # Train model
    print("\n[2/3] Training Random Forest model...")
    model = DrugConsumptionModel(random_state=42)
    metrics = model.train(X, y)

    # Save model
    print("\n[3/3] Saving model...")
    model_dir = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'drug_classifier.pkl')
    model.save(model_path)
    print(f"  Saved to: {model_path}")

    # Print metrics
    print("\n" + "=" * 60)
    print("TRAINING RESULTS")
    print("=" * 60)
    print(f"  Train Accuracy:  {metrics['train_accuracy']:.4f}")
    print(f"  Test Accuracy:   {metrics['test_accuracy']:.4f}")
    print(f"  Test Precision:  {metrics['test_precision']:.4f}")
    print(f"  Test Recall:     {metrics['test_recall']:.4f}")
    print(f"  Test F1 Score:   {metrics['test_f1']:.4f}")
    print(f"\nPer-Class Performance:")
    for cls, name in enumerate(metrics['class_names']):
        rpt = metrics['classification_report'].get(str(cls), {})
        if rpt:
            print(f"  {name:<12}: precision={rpt.get('precision', 0):.3f}, "
                  f"recall={rpt.get('recall', 0):.3f}, "
                  f"f1={rpt.get('f1-score', 0):.3f}")
    print(f"\nTop Feature Importances:")
    fi = metrics['feature_importance']
    sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)
    for i, (name, imp) in enumerate(sorted_fi[:5]):
        print(f"  {i+1}. {name}: {imp:.4f}")
    print("\n  Model training complete!")
    return metrics, model_path


if __name__ == '__main__':
    metrics, path = main()
