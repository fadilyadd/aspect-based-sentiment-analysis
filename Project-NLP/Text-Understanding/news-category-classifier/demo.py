"""
Demo script for News Category Classification.
"""

import os
import sys
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.loader import load_data
from src.models import TextClassifier


CATEGORY_ICONS = {
    "Business": "📈",
    "Sports": "⚽",
    "Politics": "🏛️",
    "Technology": "💻",
    "Entertainment": "🎬",
    "Science": "🔬",
    "Health": "🏥",
    "World": "🌍",
}


def print_header(title):
    print()
    print("=" * 65)
    print(f"  {title}")
    print("=" * 65)


def print_result(text, pred, confidence, proba):
    icon = CATEGORY_ICONS.get(pred, "📰")
    top_k = sorted(proba.items(), key=lambda x: x[1], reverse=True)[:3]
    proba_str = ", ".join([f"{CATEGORY_ICONS.get(k, '')} {k}={v:.2f}" for k, v in top_k])
    print(f"\n  {icon} Category: {pred.upper()} (confidence: {confidence:.2%})")
    print(f"     Text: {text[:80]}{'...' if len(text) > 80 else ''}")
    print(f"     Top probabilities: {proba_str}")


def main():
    print_header("News Category Classification — Demo")

    # Load data
    print("\n[1] Loading data...")
    X, y, _ = load_data(n_samples=None)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"    Train: {len(X_train)} samples  |  Test: {len(X_test)} samples")
    categories = sorted(set(y))
    for cat in categories:
        count = y.count(cat)
        icon = CATEGORY_ICONS.get(cat, "📰")
        print(f"    {icon} {cat}: {count}")

    # Train model
    print("\n[2] Training model (TF-IDF + LightGBM)...")
    model = TextClassifier()
    model.train(X_train, y_train)
    print("    Training complete!")

    # Evaluate
    print("\n[3] Evaluating model...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"    Accuracy:  {accuracy:.4f}")
    print(f"    Precision: {precision:.4f}")
    print(f"    Recall:    {recall:.4f}")
    print(f"    F1 Score:  {f1:.4f}")
    print("\n    Classification Report:")
    for line in classification_report(y_test, y_pred).split('\n'):
        if line.strip():
            print(f"      {line}")

    # Demo predictions
    print("\n[4] Demo predictions:")

    demo_texts = [
        "Stock market reaches all-time high as tech earnings exceed analyst expectations",
        "Star athlete signs record contract extension after championship victory",
        "President signs landmark climate bill into law after months of debate",
        "Tech company unveils new AI assistant with unprecedented capabilities",
        "Film breaks box office records with stunning opening weekend performance",
        "Scientists discover new species of deep-sea creature with glowing properties",
        "FDA approves revolutionary gene therapy for treating rare genetic disorder",
        "International peace talks resume between rival nations after years of conflict",
    ]

    for text in demo_texts:
        pred, confidence, proba = model.predict_single(text)
        print_result(text, pred, confidence, proba)

    # Save model
    print("\n[5] Saving model...")
    model_dir = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'news_category.pkl')
    joblib.dump(model.pipeline, model_path)
    print(f"    Saved to: {model_path}")

    print_header("Demo Complete")
    print()


if __name__ == '__main__':
    main()
