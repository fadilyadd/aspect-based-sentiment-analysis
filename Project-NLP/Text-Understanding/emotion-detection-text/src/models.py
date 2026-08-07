"""Emotion detection: TF-IDF + LogisticRegression."""
from pathlib import Path
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from src.loader import EMOTIONS, generate_texts

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def train(seed=42):
    texts, labels = generate_texts(n=400)
    vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
    X = vec.fit_transform(texts)
    X_tr, X_te, y_tr, y_te = train_test_split(X, labels, test_size=0.2, random_state=seed)
    clf = LogisticRegression(max_iter=300, random_state=seed)
    clf.fit(X_tr, y_tr)
    acc = float(accuracy_score(y_te, clf.predict(X_te)))
    joblib.dump(vec, MODELS_DIR / "vectorizer.pkl")
    joblib.dump(clf, MODELS_DIR / "clf.pkl")
    return vec, clf, acc


def load():
    vec = joblib.load(MODELS_DIR / "vectorizer.pkl")
    clf = joblib.load(MODELS_DIR / "clf.pkl")
    return vec, clf


def predict(vec, clf, texts):
    X = vec.transform(texts)
    preds = clf.predict(X)
    proba = clf.predict_proba(X)
    out = []
    for i, t in enumerate(texts):
        out.append({
            "text_preview": t[:80],
            "emotion": str(preds[i]),
            "confidence": round(float(np.max(proba[i])), 3),
            "scores": {lbl: round(float(p), 3) for lbl, p in zip(clf.classes_, proba[i])},
        })
    return out