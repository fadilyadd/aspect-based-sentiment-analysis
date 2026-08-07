import numpy as np, pandas as pd, os, joblib, lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

class ShoppingIntentModel:
    def __init__(self, model_path=None):
        self.model_path = model_path or os.path.join(
            os.path.dirname(os.path.dirname(__file__)), 'models', 'shopping_intent.pkl'
        )
        self.model = None

    def train(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        self.model = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42,
            verbose=-1,
            n_jobs=-1
        )
        self.model.fit(X_train, y_train)
        return self._evaluate(X_test, y_test)

    def _evaluate(self, X_test, y_test):
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_prob),
        }

    def predict(self, X):
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        pred = self.model.predict(X)[0]
        prob = self.model.predict_proba(X)[0]
        return {'prediction': int(pred), 'probability': float(prob[1])}

    def save(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump(self.model, self.model_path)

    def load(self):
        self.model = joblib.load(self.model_path)
