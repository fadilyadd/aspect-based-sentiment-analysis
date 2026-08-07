import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from loader import load_data
from models import DrugConsumptionModel


def run():
    """
    Run the full training pipeline.
    Returns metrics and statistics.
    """
    # Load data
    X, y, feature_names = load_data()

    # Train model
    model = DrugConsumptionModel(random_state=42)
    metrics = model.train(X, y)

    # Save model
    model_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'drug_classifier.pkl')
    model.save(model_path)

    # Stats
    stats = {
        'n_samples': int(X.shape[0]),
        'n_features': int(X.shape[1]),
        'feature_names': feature_names,
        'model_saved': model_path,
    }

    return {
        'metrics': metrics,
        'stats': stats,
    }


if __name__ == '__main__':
    result = run()
    print("\n=== Drug Consumption Classification Pipeline ===")
    print(f"\nMetrics:")
    for k, v in result['metrics'].items():
        if k not in ('classification_report', 'feature_importance', 'class_names'):
            print(f"  {k}: {v:.4f}")
    print(f"\nFeature Importance:")
    fi = result['metrics']['feature_importance']
    sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)
    for name, imp in sorted_fi:
        print(f"  {name}: {imp:.4f}")
    print(f"\nStats: {result['stats']}")
