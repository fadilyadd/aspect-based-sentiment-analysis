import os
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from .models import build_pipeline, get_model_name
from .loader import load_data


class FakeNewsPipeline:
    def __init__(self):
        self.model_name = get_model_name()
        self.model_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
        self.model_path = os.path.join(self.model_dir, 'fake_news_model.pkl')
        self.pipeline = None
        self._metrics = {}

    def run(self, retrain=False):
        """Run the full training pipeline and return metrics."""
        if os.path.exists(self.model_path) and not retrain:
            print(f"[pipeline] Loading existing model from {self.model_path}")
            self.pipeline = joblib.load(self.model_path)
            return self._metrics

        print("[pipeline] Loading data...")
        X, y, _ = load_data()
        print(f"[pipeline] Dataset: {len(X)} samples, class dist: {dict(zip(*np.unique(y, return_counts=True)))}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        print("[pipeline] Building and training pipeline...")
        self.pipeline = build_pipeline()
        self.pipeline.fit(X_train, y_train)

        y_pred = self.pipeline.predict(X_test)
        y_proba = self.pipeline.predict_proba(X_test)

        self._metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
        }

        print("\n[pipeline] Training Results:")
        print(f"  Accuracy:  {self._metrics['accuracy']:.4f}")
        print(f"  Precision: {self._metrics['precision']:.4f}")
        print(f"  Recall:    {self._metrics['recall']:.4f}")
        print(f"  F1 Score:  {self._metrics['f1']:.4f}")
        print("\n[pipeline] Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['REAL', 'FAKE']))

        # Save model
        os.makedirs(self.model_dir, exist_ok=True)
        joblib.dump(self.pipeline, self.model_path)
        print(f"[pipeline] Model saved to {self.model_path}")
        return self._metrics

    def predict(self, title, text):
        """Predict fake/real for a given article."""
        if self.pipeline is None:
            self.pipeline = joblib.load(self.model_path)
        combined = f"{title} {text}"
        pred = self.pipeline.predict([combined])[0]
        proba = self.pipeline.predict_proba([combined])[0]
        confidence = float(max(proba))
        return {
            'prediction': 'FAKE' if pred == 1 else 'REAL',
            'confidence': round(confidence, 4),
            'label': int(pred),
        }

    @property
    def metrics(self):
        return self._metrics
