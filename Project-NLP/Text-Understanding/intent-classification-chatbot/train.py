import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.loader import load_data
from src.models import IntentModel
from src.pipeline import Pipeline

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "intent_model.pkl")


def main():
    print("=" * 60)
    print("  INTENT CLASSIFICATION - MODEL TRAINING")
    print("=" * 60)

    print("\n[1/4] Loading data...")
    X, y, _ = load_data()
    print(f"  Loaded {len(X)} samples")
    print(f"  Intents: {sorted(set(y))}")

    print("\n[2/4] Training model...")
    model = IntentModel()
    train_pipeline = Pipeline(model)
    metrics, X_test, y_test, y_pred = train_pipeline.run(X, y)

    print("\n[3/4] Evaluation:")
    print(f"  Accuracy:       {metrics['accuracy']:.4f}")
    print(f"  F1 (macro):     {metrics['f1_macro']:.4f}")
    print(f"  F1 (weighted):  {metrics['f1_weighted']:.4f}")

    print("\n  Per-class report:")
    for intent, data in metrics["classification_report"].items():
        if intent not in ("accuracy", "macro avg", "weighted avg"):
            print(f"    {intent:20s}  P={data['precision']:.3f}  "
                  f"R={data['recall']:.3f}  F1={data['f1-score']:.3f}  "
                  f"support={int(data['support'])}")

    print("\n[4/4] Saving model to models/intent_model.pkl ...")
    model.save(MODEL_PATH)
    print(f"  Model saved: {os.path.abspath(MODEL_PATH)}")
    print("\nDone!")


if __name__ == "__main__":
    main()
