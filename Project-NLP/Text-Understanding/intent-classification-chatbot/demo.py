import os
import sys

_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _script_dir)

from src.models import IntentModel
from src.loader import load_data

MODEL_PATH = os.path.join(_script_dir, "models", "intent_model.pkl")


def main():
    print("=" * 60)
    print("  INTENT CLASSIFICATION - DEMO")
    print("=" * 60)

    if not os.path.exists(MODEL_PATH):
        print("\nNo trained model found. Run: python train.py")
        sys.exit(1)

    model = IntentModel().load(MODEL_PATH)
    print(f"\nModel loaded from: {MODEL_PATH}")
    print(f"Classes: {list(model.classes_)}")

    test_messages = [
        "Hello there!",
        "Goodbye, see you later!",
        "What's the weather like today?",
        "I want a refund on my order",
        "Where is my package?",
        "Your service is amazing, thank you!",
        "How do I reset my password?",
        "This is completely unacceptable!",
        "Tell me a joke",
        "Do you have this in blue?",
    ]

    print("\n" + "-" * 60)
    print(f"  {'#':<3}  {'Message':<40}  {'Predicted Intent'}")
    print("-" * 60)
    for i, msg in enumerate(test_messages, 1):
        pred = model.predict([msg])[0]
        proba = model.predict_proba([msg])[0]
        conf = max(proba)
        print(f"  {i:<3}  {msg:<40}  {pred} ({conf:.2f})")
    print("-" * 60)
    print(f"\nDemo complete.")


if __name__ == '__main__':
    main()
