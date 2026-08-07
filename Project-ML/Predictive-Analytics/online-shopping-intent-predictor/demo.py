"""
Demo script for Online Shopping Intent Predictor.
Runs predictions on sample data and prints formatted results.
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from src.models import ShoppingIntentModel
from src.loader import load_data

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'shopping_intent.pkl')

def main():
    print("=" * 65)
    print("  ONLINE SHOPPING INTENT PREDICTOR — Demo")
    print("=" * 65)

    # Load model
    model = ShoppingIntentModel(model_path=MODEL_PATH)
    if os.path.exists(MODEL_PATH):
        model.load()
        print(f"\n[OK] Model loaded from: models/shopping_intent.pkl")
    else:
        print("\n[!] No saved model — training from scratch...")
        from src.pipeline import Pipeline
        Pipeline().run()
        model = ShoppingIntentModel(model_path=MODEL_PATH)
        model.load()

    # Load data for sample predictions
    X, y, features = load_data()
    print(f"[OK] Data loaded: {len(X)} records")

    # Demo predictions on 5 sample records
    print("\n" + "-" * 65)
    print(f"  {'#':<3} {'Actual':<8} {'Predicted':<10} {'Prob(Buy)':<10} {'Decision'}")
    print("-" * 65)

    for i in range(5):
        sample = X.iloc[[i]]
        actual = y.iloc[i]
        result = model.predict(sample)
        label = "BUY" if result['prediction'] == 1 else "SKIP"
        decision = "✓ Correct" if result['prediction'] == actual else "✗ Wrong"
        print(f"  {i+1:<3} {'Buy' if actual else 'No Buy':<8} "
              f"{'Buy' if result['prediction'] else 'No Buy':<10} "
              f"{result['probability']:.4f}       {decision}")

    # Aggregate stats
    all_preds = [model.predict(X.iloc[[i]])['prediction'] for i in range(len(X))]
    all_probs = [model.predict(X.iloc[[i]])['probability'] for i in range(len(X))]
    from sklearn.metrics import accuracy_score
    acc = accuracy_score(y, all_preds)
    avg_prob = sum(all_probs) / len(all_probs)
    print("-" * 65)
    print(f"\n  Dataset Accuracy: {acc:.4f}")
    print(f"  Avg Purchase Probability: {avg_prob:.4f}")
    print(f"  Predicted Purchases: {sum(all_preds)} / {len(all_preds)} "
          f"({sum(all_preds)/len(all_preds):.1%})")
    print("\n" + "=" * 65)
    print("  Demo complete!")
    print("=" * 65)

if __name__ == '__main__':
    main()
