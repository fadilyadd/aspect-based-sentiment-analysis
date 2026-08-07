import os
import sys

_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _script_dir)

from src.models import EmojiModel

MODEL_PATH = os.path.join(_script_dir, "models", "emoji_model.pkl")


def main():
    print("=" * 60)
    print("  EMOJI PREDICTION - DEMO")
    print("=" * 60)

    if not os.path.exists(MODEL_PATH):
        print("\nNo trained model found. Run: python train.py")
        sys.exit(1)

    model = EmojiModel().load(MODEL_PATH)
    print(f"\nModel loaded from: {MODEL_PATH}")
    print(f"Categories: {list(model.classes_)}")

    test_texts = [
        "I'm so happy today! Everything is wonderful!",
        "My cat is sleeping on my lap right now.",
        "I'm cooking pasta for dinner tonight.",
        "I'm going to the gym this morning.",
        "I just bought a new laptop!",
        "All done! Task completed!",
        "Yay! Great news!",
        "The dog followed me home.",
        "Chocolate cake is my weakness!",
        "The concert last night was amazing!",
    ]

    print("\n" + "-" * 60)
    print(f"  {'#':<3}  {'Text':<40}  {'Category'}")
    print("-" * 60)
    for i, txt in enumerate(test_texts, 1):
        pred = model.predict([txt])[0]
        proba = model.predict_proba([txt])[0]
        conf = max(proba)
        short = txt[:38] + ".." if len(txt) > 40 else txt
        print(f"  {i:<3}  {short:<40}  {pred} ({conf:.2f})")
    print("-" * 60)
    print(f"\nDemo complete.")


if __name__ == "__main__":
    main()
