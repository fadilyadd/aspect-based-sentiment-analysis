import numpy as np, pandas as pd, os, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

class WineQualityModel:
    def __init__(self, model_path=None):
        self.model_path = model_path or os.path.join(
            os.path.dirname(os.path.dirname(__file__)), 'models', 'wine_quality.pkl'
        )
        self.model = None
        self.classes_ = [3, 4, 5, 6, 7, 8, 9]

    def train(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        self.model = RandomForestClassifier(
            n_estimators=300,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        self.model.fit(X_train, y_train)
        return self._evaluate(X_test, y_test)

    def _evaluate(self, X_test, y_test):
        y_pred = self.model.predict(X_test)
        report = classification_report(y_test, y_pred, labels=self.classes_, zero_division=0, output_dict=True)
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'macro_precision': report['macro avg']['precision'],
            'macro_recall': report['macro avg']['recall'],
            'macro_f1': report['macro avg']['f1-score'],
            'weighted_f1': report['weighted avg']['f1-score'],
        }

    def predict(self, X):
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        pred = self.model.predict(X)[0]
        proba = self.model.predict_proba(X)[0]
        return {
            'prediction': int(pred),
            'probability': {str(self.classes_[i]): float(proba[i]) for i in range(len(self.classes_))},
            'label': f"Quality {pred}"
        }

    def save(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump(self.model, self.model_path)

    def load(self):
        self.model = joblib.load(self.model_path)
