"""
Training pipeline for IMDB sentiment analysis.
Loads data, trains the TF-IDF + Logistic Regression model, evaluates, and saves.
"""

import os
import sys
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.loader import load_data
from src.models import TextClassifier


class Pipeline:
    """End-to-end training pipeline for sentiment analysis."""

    def __init__(self):
        self.model = None
        self.metrics = {}

    def run(self, data_dir=None, test_size=0.2, random_state=42):
        print("=" * 60)
        print("IMDB Sentiment Analysis — Training Pipeline")
        print("=" * 60)

        # 1. Load data
        print("\n[1/5] Loading data...")
        X, y, feature_names = load_data(data_dir)
        print(f"  Samples: {len(X)}")
        print(f"  Features: {feature_names}")
        print(f"  Classes: {sorted(set(y))}")

        # 2. Train/test split
        print(f"\n[2/5] Splitting data (test_size={test_size})...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

        # 3. Train model
        print("\n[3/5] Training TF-IDF + Logistic Regression...")
        self.model = TextClassifier()
        self.model.train(X_train, y_train)
        print("  Training complete!")

        # 4. Evaluate
        print("\n[4/5] Evaluating model...")
        y_pred = self.model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')

        self.metrics = {
            'accuracy': round(accuracy, 4),
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1': round(f1, 4),
        }

        print(f"  Accuracy:  {self.metrics['accuracy']:.4f}")
        print(f"  Precision: {self.metrics['precision']:.4f}")
        print(f"  Recall:    {self.metrics['recall']:.4f}")
        print(f"  F1 Score:  {self.metrics['f1']:.4f}")

        # Per-class breakdown
        from sklearn.metrics import classification_report
        print("\n  Classification Report:")
        report_lines = classification_report(y_test, y_pred).split('\n')
        for line in report_lines:
            if line.strip():
                print(f"    {line}")

        # 5. Save model
        print("\n[5/5] Saving model...")
        model_dir = os.path.join(os.path.dirname(__file__), 'models')
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, 'sentiment_imdb.pkl')

        import joblib
        joblib.dump(self.model.pipeline, model_path)
        print(f"  Saved to: {model_path}")

        stats = {
            'total_samples': len(X),
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'n_features': feature_names,
            'classes': sorted(set(y)),
            'model_path': model_path,
        }

        print("\n" + "=" * 60)
        print("Training complete!")
        print("=" * 60)

        return {'metrics': self.metrics, 'stats': stats}


if __name__ == '__main__':
    p = Pipeline()
    result = p.run()
    print(json.dumps(result, indent=2))
