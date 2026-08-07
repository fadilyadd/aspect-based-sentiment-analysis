"""
Demo script for Spam Email Classification.
"""

import os
import sys
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.loader import load_data
from src.models import TextClassifier


def print_header(title):
    print()
    print("=" * 65)
    print(f"  {title}")
    print("=" * 65)


def print_result(text, pred, confidence, proba):
    label_icon = "🚫 SPAM" if pred == "spam" else "✅ HAM"
    print(f"\n  {label_icon} (confidence: {confidence:.2%})")
    print(f"     Text: {text[:80]}{'...' if len(text) > 80 else ''}")
    print(f"     Probabilities: ham={proba.get('ham', 0):.3f}, spam={proba.get('spam', 0):.3f}")


def main():
    print_header("Spam Email Classification — Demo")

    # Load data
    print("\n[1] Loading data...")
    X, y, _ = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"    Train: {len(X_train)} samples  |  Test: {len(X_test)} samples")
    print(f"    Classes: ham={y.count('ham')}, spam={y.count('spam')}")

    # Train model
    print("\n[2] Training model (TF-IDF + Random Forest)...")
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
        "URGENT! You have won a free iPhone 15! Click here immediately to claim your prize.",
        "Hi Team, Please find attached the quarterly financial report for your review.",
        "Congratulations! Your email address has been selected as the winner of our lottery.",
        "Hi John, Thanks for the meeting yesterday. I have sent over the contract for your signature.",
        "FREE MONEY! Click this link to get a $1000 Amazon gift card. Survey takes only 2 minutes.",
        "Your order has been shipped and should arrive within 3-5 business days. Tracking: 1Z999AA1.",
    ]

    for text in demo_texts:
        pred, confidence, proba = model.predict_single(text)
        print_result(text, pred, confidence, proba)

    # Save model
    print("\n[5] Saving model...")
    model_dir = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'spam_email.pkl')
    joblib.dump(model.pipeline, model_path)
    print(f"    Saved to: {model_path}")

    print_header("Demo Complete")
    print()


if __name__ == '__main__':
    main()
