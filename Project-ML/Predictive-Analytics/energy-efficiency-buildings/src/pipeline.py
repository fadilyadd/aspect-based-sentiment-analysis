"""Pipeline for Energy Efficiency Buildings."""
from sklearn.metrics import r2_score
import joblib
import os
from .loader import load_synthetic, FEATURE_COLS, TARGET_COLS
from .models import build_rf


def train_and_evaluate():
    df = load_synthetic(500, seed=42)
    X = df[FEATURE_COLS]
    y = df[TARGET_COLS]
    split = int(len(X) * 0.8)
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    y_tr, y_te = y.iloc[:split], y.iloc[split:]

    model = build_rf()
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    r2_h = r2_score(y_te['heating_load'], pred[:, 0])
    r2_c = r2_score(y_te['cooling_load'], pred[:, 1])
    r2_total = r2_score(y_te.values, pred)
    print("=== RandomForest ===")
    print(f"R2 Heating: {r2_h:.4f}  R2 Cooling: {r2_c:.4f}  R2 Total: {r2_total:.4f}")

    return model


def save_models(model, path='models'):
    os.makedirs(path, exist_ok=True)
    joblib.dump(model, f'{path}/model.pkl')


def load_models(path='models'):
    return joblib.load(f'{path}/model.pkl')


def predict(model, features):
    pred = model.predict([features])[0]
    return {'heating_load': float(pred[0]), 'cooling_load': float(pred[1])}
