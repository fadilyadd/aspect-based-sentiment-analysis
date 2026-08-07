"""Pipeline for Crop Recommendation."""
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
import joblib
import os
from .loader import load_synthetic, FEATURE_COLS, CROP_TYPES
from .models import build_dt, build_rf


def train_and_evaluate():
    df = load_synthetic(1000, seed=42)
    le = LabelEncoder()
    y_enc = le.fit_transform(df['crop_type'])
    X = df[FEATURE_COLS]
    split = int(len(X) * 0.8)
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    y_tr, y_te = y_enc[:split], y_enc[split:]

    dt = build_dt()
    dt.fit(X_tr, y_tr)
    dt_pred = dt.predict(X_te)
    print("=== DecisionTree ===")
    print(classification_report(y_te, dt_pred, target_names=le.classes_))

    rf = build_rf()
    rf.fit(X_tr, y_tr)
    rf_pred = rf.predict(X_te)
    print("=== RandomForest ===")
    print(classification_report(y_te, rf_pred, target_names=le.classes_))

    return rf, le


def save_models(model, le, path='models'):
    os.makedirs(path, exist_ok=True)
    joblib.dump(model, f'{path}/model.pkl')
    joblib.dump(le, f'{path}/label_encoder.pkl')


def load_models(path='models'):
    model = joblib.load(f'{path}/model.pkl')
    le = joblib.load(f'{path}/label_encoder.pkl')
    return model, le


def predict(model, le, features):
    pred = model.predict([features])[0]
    return le.inverse_transform([pred])[0]
