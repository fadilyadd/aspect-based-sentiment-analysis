import os
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from .models import build_pipeline, get_model_name
from .loader import load_data


class LanguageDetectionPipeline:
    def __init__(self):
        self.model_name = get_model_name()
        self.model_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
        self.model_path = os.path.join(self.model_dir, 'lang_detect_model.pkl')
        self.pipeline = None
        self.label_encoder = None
        self._metrics = {}

    def run(self, retrain=False):
        """Run the full training pipeline and return metrics."""
        if os.path.exists(self.model_path) and not retrain:
            print(f"[pipeline] Loading existing model from {self.model_path}")
            saved = joblib.load(self.model_path)
            self.pipeline = saved['pipeline']
            self.label_encoder = saved.get('label_encoder')
            return self._metrics

        print("[pipeline] Loading data...")
        X, y, _ = load_data()
        print(f"[pipeline] Dataset: {len(X)} samples, {len(np.unique(y))} languages")

        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )

        print("[pipeline] Building and training pipeline...")
        self.pipeline = build_pipeline()
        self.pipeline.fit(X_train, y_train)

        y_pred = self.pipeline.predict(X_test)
        self._metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
        }

        print("\n[pipeline] Training Results:")
        print(f"  Accuracy: {self._metrics['accuracy']:.4f}")
        print("\n[pipeline] Classification Report:")
        print(classification_report(y_test, y_pred, target_names=self.label_encoder.classes_))

        # Save model + label encoder
        os.makedirs(self.model_dir, exist_ok=True)
        joblib.dump({'pipeline': self.pipeline, 'label_encoder': self.label_encoder}, self.model_path)
        print(f"[pipeline] Model saved to {self.model_path}")
        return self._metrics

    def predict(self, text):
        """Detect language for a given text."""
        if self.pipeline is None:
            saved = joblib.load(self.model_path)
            self.pipeline = saved['pipeline']
            self.label_encoder = saved['label_encoder']

        pred_encoded = self.pipeline.predict([text])[0]
        proba = self.pipeline.predict_proba([text])[0]
        lang_idx = pred_encoded
        lang = self.label_encoder.inverse_transform([lang_idx])[0]
        confidence = float(max(proba))

        all_probs = {
            self.label_encoder.classes_[i]: round(float(p), 4)
            for i, p in enumerate(proba)
        }

        return {
            'language': lang,
            'confidence': round(confidence, 4),
            'all_probabilities': all_probs,
        }

    @property
    def metrics(self):
        return self._metrics
