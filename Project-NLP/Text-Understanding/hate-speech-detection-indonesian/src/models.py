"""Hate speech classifier: TF-IDF + LogisticRegression."""
from pathlib import Path
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def train(seed: int = 42):
    from src.loader import load_data
    texts, labels = load_data()
    vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
    X = vec.fit_transform(texts)
    X_tr, X_te, y_tr, y_te = train_test_split(X, labels, test_size=0.2, random_state=seed, stratify=labels)
    clf = LogisticRegression(max_iter=300, random_state=seed)
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_te)
    acc = float(accuracy_score(y_te, preds))
    f1 = float(f1_score(y_te, preds, pos_label="hate"))
    joblib.dump(vec, MODELS_DIR / "vectorizer.pkl")
    joblib.dump(clf, MODELS_DIR / "clf.pkl")
    return vec, clf, acc, f1


def load():
    vec = joblib.load(MODELS_DIR / "vectorizer.pkl")
    clf = joblib.load(MODELS_DIR / "clf.pkl")
    return vec, clf


def predict(vec, clf, texts: list[str]):
    X = vec.transform(texts)
    preds = clf.predict(X)
    proba = clf.predict_proba(X)
    out = []
    for i, t in enumerate(texts):
        out.append({
            "text_preview": t[:80],
            "label": str(preds[i]),
            "confidence": round(float(np.max(proba[i])), 3),
        })
    return out
