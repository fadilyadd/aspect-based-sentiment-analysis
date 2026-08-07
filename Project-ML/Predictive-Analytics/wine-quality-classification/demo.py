"""
Demo script for Wine Quality Classification.
Runs predictions on sample data and prints formatted results.
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from src.models import WineQualityModel
from src.loader import load_data

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'wine_quality.pkl')

def quality_label(q):
    if q <= 4: return "Low"
    if q <= 6: return "Medium"
    return "High"

def main():
    print("=" * 70)
    print("  WINE QUALITY CLASSIFICATION — Demo")
    print("=" * 70)

    # Load model
    model = WineQualityModel(model_path=MODEL_PATH)
    if os.path.exists(MODEL_PATH):
        model.load()
        print(f"\n[OK] Model loaded from: models/wine_quality.pkl")
    else:
        print("\n[!] No saved model — training from scratch...")
        from src.pipeline import Pipeline
        Pipeline().run()
        model = WineQualityModel(model_path=MODEL_PATH)
        model.load()

    # Load data
    X, y, features = load_data()
    print(f"[OK] Data loaded: {len(X)} records")

    # Demo predictions on 5 sample records
    print("\n" + "-" * 70)
    print(f"  {'#':<3} {'Actual Q':<9} {'Predicted Q':<12} {'Label':<8} {'Status'}")
    print("-" * 70)

    for i in range(5):
        sample = X.iloc[[i]]
        actual = y.iloc[i]
        result = model.predict(sample)
        q = result['prediction']
        label = quality_label(q)
        actual_label = quality_label(actual)
        status = "✓ Correct" if q == actual else f"✗ Wrong (expected {actual})"
        print(f"  {i+1:<3} {actual} ({actual_label:<6}) {q} ({label:<7})   {status}")

    # Per-class summary
    from sklearn.metrics import classification_report
    all_preds = [model.predict(X.iloc[[i]])['prediction'] for i in range(len(X))]
    print("\n" + "-" * 70)
    print("  Per-Class Prediction Summary")
    print("-" * 70)
    # Quick class-level accuracy
    from collections import Counter
    correct = sum(1 for a, p in zip(y, all_preds) if a == p)
    print(f"  Overall Accuracy: {correct}/{len(y)} = {correct/len(y):.4f}")

    dist = Counter(all_preds)
    for q in sorted(dist.keys()):
        print(f"  Quality {q}: {dist[q]} predictions")

    print("\n" + "=" * 70)
    print("  Demo complete!")
    print("=" * 70)

if __name__ == '__main__':
    main()
