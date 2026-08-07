"""Aspect-based sentiment: TF-IDF + LogisticRegression per aspect."""
from pathlib import Path
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.loader import ASPECTS

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SENTIMENT_LABELS = ["neg", "neutral", "pos"]


def train(df, seed=42):
    """Train one vectorizer + 4 LogisticRegression classifiers (one per aspect)."""
    vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X = vec.fit_transform(df["review_text"].astype(str))
    joblib.dump(vec, MODELS_DIR / "vectorizer.pkl")

    classifiers = {}
    accuracies = {}
    rng = np.random.default_rng(seed)
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=seed)
    for aspect in ASPECTS:
        y = df[aspect].values
        clf = LogisticRegression(max_iter=300, random_state=seed)
        clf.fit(X[train_idx], y[train_idx])
        acc = float(clf.score(X[test_idx], y[test_idx]))
        classifiers[aspect] = clf
        accuracies[aspect] = acc
        joblib.dump(clf, MODELS_DIR / f"clf_{aspect}.pkl")
    return vec, classifiers, accuracies


def load():
    vec = joblib.load(MODELS_DIR / "vectorizer.pkl")
    classifiers = {a: joblib.load(MODELS_DIR / f"clf_{a}.pkl") for a in ASPECTS}
    return vec, classifiers


def predict(vec, classifiers, texts):
    X = vec.transform(texts)
    out = []
    for i, t in enumerate(texts):
        aspects = {}
        for a, clf in classifiers.items():
            label = clf.predict(X[i])[0]
            proba = clf.predict_proba(X[i])
            aspects[a] = {
                "sentiment": label,
                "confidence": round(float(np.max(proba)), 3),
                "scores": {lbl: round(float(p), 3) for lbl, p in zip(clf.classes_, proba[0])},
            }
        out.append({"text_preview": t[:80], "aspects": aspects})
    return out