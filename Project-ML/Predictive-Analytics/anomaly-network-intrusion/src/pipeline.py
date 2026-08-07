"""Pipeline for Network Intrusion Anomaly Detection."""
from sklearn.metrics import precision_score, recall_score, f1_score
import joblib
import os
from .loader import load_synthetic, FEATURE_COLS
from .models import build_iforest, build_rf


def train_and_evaluate():
    df = load_synthetic(1000, seed=42)
    X = df[FEATURE_COLS]
    y_true = (df['label'] == 'anomaly').astype(int).values
    split = int(len(X) * 0.8)
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    y_tr, y_te = y_true[:split], y_true[split:]

    if_model = build_iforest()
    if_model.fit(X_tr)
    if_pred = (if_model.predict(X_te) == -1).astype(int)
    print("=== IsolationForest ===")
    print(f"Precision: {precision_score(y_te, if_pred):.4f}  "
          f"Recall: {recall_score(y_te, if_pred):.4f}  "
          f"F1: {f1_score(y_te, if_pred):.4f}")

    rf = build_rf()
    rf.fit(X_tr, y_tr)
    rf_pred = rf.predict(X_te)
    print("=== RandomForest ===")
    print(f"Precision: {precision_score(y_te, rf_pred):.4f}  "
          f"Recall: {recall_score(y_te, rf_pred):.4f}  "
          f"F1: {f1_score(y_te, rf_pred):.4f}")

    return rf


def save_models(model, path='models'):
    os.makedirs(path, exist_ok=True)
    joblib.dump(model, f'{path}/model.pkl')


def load_models(path='models'):
    return joblib.load(f'{path}/model.pkl')


def predict(model, features):
    pred = model.predict([features])[0]
    return 'anomaly' if pred == 1 else 'normal'
