"""Profanity filter: TF-IDF + LogisticRegression for is_clean classification."""
from pathlib import Path
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_score, recall_score

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def train(texts: list[str], labels: list[int], seed: int = 42):
    vec = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    X = vec.fit_transform(texts)
    clf = LogisticRegression(random_state=seed, max_iter=200)
    clf.fit(X, labels)
    joblib.dump(vec, MODELS_DIR / "vectorizer.pkl")
    joblib.dump(clf, MODELS_DIR / "clf.pkl")
    return vec, clf


def load():
    return joblib.load(MODELS_DIR / "vectorizer.pkl"), joblib.load(MODELS_DIR / "clf.pkl")


def predict(texts: list[str]) -> list[dict]:
    from src.loader import PROFANITY_WORDS, sanitize_text
    vec, clf = load()
    X = vec.transform(texts)
    preds = clf.predict(X)
    probs = clf.predict_proba(X)[:, 1]
    out = []
    for t, p, pr in zip(texts, preds, probs):
        found = [w for w in PROFANITY_WORDS if w in t.lower()]
        out.append({
            "text": t,
            "is_clean": bool(int(p)),
            "confidence": round(float(pr if p else 1 - pr), 2),
            "found_words": found,
            "sanitized": sanitize_text(t, found),
        })
    return out


def precision_recall(texts, labels) -> tuple[float, float]:
    vec, clf = load()
    X = vec.transform(texts)
    p = clf.predict(X)
    prec = precision_score(labels, p, zero_division=0)
    rec = recall_score(labels, p, zero_division=0)
    return round(float(prec), 3), round(float(rec), 3)
