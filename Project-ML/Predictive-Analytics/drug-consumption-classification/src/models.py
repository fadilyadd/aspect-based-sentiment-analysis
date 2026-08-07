import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


class DrugConsumptionModel:
    """Random Forest multi-class classifier for drug consumption classification."""

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.model = RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=random_state,
            n_jobs=-1,
        )
        self._is_trained = False
        self._class_names = ['non-user', 'ever-user', 'recent-user']

    def train(self, X, y):
        """Train Random Forest multi-class classifier."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, stratify=y
        )

        self.model.fit(X_train, y_train)

        # Predictions
        y_pred_train = self.model.predict(X_train)
        y_pred_test = self.model.predict(X_test)

        # Metrics
        train_acc = accuracy_score(y_train, y_pred_train)
        test_acc = accuracy_score(y_test, y_pred_test)
        test_precision = precision_score(y_test, y_pred_test, average='weighted')
        test_recall = recall_score(y_test, y_pred_test, average='weighted')
        test_f1 = f1_score(y_test, y_pred_test, average='weighted')

        # Per-class metrics
        report = classification_report(y_test, y_pred_test, output_dict=True)

        # Feature importance
        importance = dict(zip(
            ['Age', 'Gender', 'Education', 'Country', 'Ethnicity',
             'Neuroticism', 'Extraversion', 'Openness', 'Agreeableness',
             'Conscientiousness', 'Impulsiveness', 'SensationSeeing',
             'Caffeine', 'Chocolate'],
            [float(v) for v in self.model.feature_importances_]
        ))

        self._is_trained = True
        self._train_acc = train_acc
        self._test_acc = test_acc
        self._test_precision = test_precision
        self._test_recall = test_recall
        self._test_f1 = test_f1

        return {
            'train_accuracy': float(train_acc),
            'test_accuracy': float(test_acc),
            'test_precision': float(test_precision),
            'test_recall': float(test_recall),
            'test_f1': float(test_f1),
            'classification_report': report,
            'feature_importance': importance,
            'class_names': self._class_names,
        }

    def predict(self, X):
        """Predict drug use class."""
        if not self._is_trained:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict(X)

    def predict_proba(self, X):
        """Predict class probabilities."""
        if not self._is_trained:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict_proba(X)

    def save(self, path):
        """Save model to file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            'model': self.model,
            'is_trained': self._is_trained,
            'class_names': self._class_names,
            'train_accuracy': getattr(self, '_train_acc', None),
            'test_accuracy': getattr(self, '_test_acc', None),
            'test_precision': getattr(self, '_test_precision', None),
            'test_recall': getattr(self, '_test_recall', None),
            'test_f1': getattr(self, '_test_f1', None),
        }, path)

    def load(self, path):
        """Load model from file."""
        data = joblib.load(path)
        self.model = data['model']
        self._is_trained = data['is_trained']
        self._class_names = data.get('class_names', ['non-user', 'ever-user', 'recent-user'])
        self._train_acc = data.get('train_accuracy')
        self._test_acc = data.get('test_accuracy')
        self._test_precision = data.get('test_precision')
        self._test_recall = data.get('test_recall')
        self._test_f1 = data.get('test_f1')
