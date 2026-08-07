"""
Demo script for IMDB Sentiment Analysis.
Runs the full pipeline and demonstrates predictions.
"""

import os
import sys
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.loader import load_data
from src.models import TextClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


def print_header(title):
    print()
    print("=" * 65)
    print(f"  {title}")
    print("=" * 65)


def print_result(text, pred, confidence, proba):
    label_icon = "✅" if pred == "positive" else "❌"
    print(f"\n  {label_icon} Sentiment: {pred.upper()} (confidence: {confidence:.2%})")
    print(f"     Text: {text[:80]}{'...' if len(text) > 80 else ''}")
    print(f"     Probabilities: positive={proba.get('positive', 0):.3f}, negative={proba.get('negative', 0):.3f}")


def main():
    print_header("IMDB Sentiment Analysis — Demo")

    # ── Load data ──────────────────────────────────────────────
    print("\n[1] Loading data...")
    X, y, _ = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"    Train: {len(X_train)} samples  |  Test: {len(X_test)} samples")
    print(f"    Classes: positive={y.count('positive')}, negative={y.count('negative')}")

    # ── Train model ─────────────────────────────────────────────
    print("\n[2] Training model (TF-IDF + Logistic Regression)...")
    model = TextClassifier()
    model.train(X_train, y_train)
    print("    Training complete!")

    # ── Evaluate ────────────────────────────────────────────────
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

    # ── Demo predictions ────────────────────────────────────────
    print("\n[4] Demo predictions:")

    demo_texts = [
        "This movie was absolutely amazing! The acting was superb and the plot was captivating.",
        "Absolutely terrible film. The worst movie I have ever seen. Complete waste of time.",
        "I thought it was okay. Not great, not terrible. Just average.",
        "Brilliant cinematography and outstanding performances from the entire cast.",
        "Boring, predictable, and poorly written. I regret watching this movie.",
    ]

    for text in demo_texts:
        pred, confidence, proba = model.predict_single(text)
        print_result(text, pred, confidence, proba)

    # ── Save model ───────────────────────────────────────────────
    print("\n[5] Saving model...")
    model_dir = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'sentiment_imdb.pkl')
    joblib.dump(model.pipeline, model_path)
    print(f"    Saved to: {model_path}")

    print_header("Demo Complete")
    print()


if __name__ == '__main__':
    main()
