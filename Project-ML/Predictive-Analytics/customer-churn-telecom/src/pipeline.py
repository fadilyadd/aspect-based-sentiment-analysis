"""Pipeline for Customer Churn (Telecom)."""
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib
import os
from .loader import load_synthetic, FEATURE_COLS
from .models import build_gb


def train_and_evaluate():
    df = load_synthetic(1000, seed=42)
    X = df[FEATURE_COLS]
    y = df['churn']
    split = int(len(X) * 0.8)
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    y_tr, y_te = y.iloc[:split], y.iloc[split:]

    model = build_gb()
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, y_proba)
    cm = confusion_matrix(y_te, y_pred)
    print("=== GradientBoosting ===")
    print(f"ROC-AUC: {auc:.4f}")
    print(f"Confusion Matrix:\n{cm}")

    return model


def save_models(model, path='models'):
    os.makedirs(path, exist_ok=True)
    joblib.dump(model, f'{path}/model.pkl')


def load_models(path='models'):
    return joblib.load(f'{path}/model.pkl')


def predict(model, features):
    pred = model.predict([features])[0]
    proba = model.predict_proba([features])[0][1]
    return {'churn': 'yes' if pred == 1 else 'no', 'probability': float(proba)}
