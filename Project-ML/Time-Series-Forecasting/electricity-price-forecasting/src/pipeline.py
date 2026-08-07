"""Pipeline for Electricity Price Forecasting."""
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import os
import numpy as np
from .loader import load_synthetic, FEATURE_COLS
from .models import build_lr, build_rf


def train_and_evaluate():
    df = load_synthetic(500, seed=42)
    X = df[FEATURE_COLS]
    y = df['price']
    split = int(len(X) * 0.8)
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    y_tr, y_te = y.iloc[:split], y.iloc[split:]

    lr = build_lr()
    lr.fit(X_tr, y_tr)
    lr_pred = lr.predict(X_te)
    mae_lr = mean_absolute_error(y_te, lr_pred)
    rmse_lr = np.sqrt(mean_squared_error(y_te, lr_pred))
    print("=== LinearRegression ===")
    print(f"MAE: {mae_lr:.4f}  RMSE: {rmse_lr:.4f}")

    rf = build_rf()
    rf.fit(X_tr, y_tr)
    rf_pred = rf.predict(X_te)
    mae_rf = mean_absolute_error(y_te, rf_pred)
    rmse_rf = np.sqrt(mean_squared_error(y_te, rf_pred))
    print("=== RandomForest ===")
    print(f"MAE: {mae_rf:.4f}  RMSE: {rmse_rf:.4f}")

    return rf


def save_models(model, path='models'):
    os.makedirs(path, exist_ok=True)
    joblib.dump(model, f'{path}/model.pkl')


def load_models(path='models'):
    return joblib.load(f'{path}/model.pkl')


def predict(model, features):
    return float(model.predict([features])[0])
