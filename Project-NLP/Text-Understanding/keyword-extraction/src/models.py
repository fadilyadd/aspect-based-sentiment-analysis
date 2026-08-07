"""Keyword extraction: corpus TF-IDF, top-k per document."""
from pathlib import Path
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def train(seed: int = 42):
    from src.loader import load_data
    docs, _ = load_data()
    vec = TfidfVectorizer(max_features=1000, ngram_range=(1, 1))
    X = vec.fit_transform(docs)
    joblib.dump(vec, MODELS_DIR / "vectorizer.pkl")
    return vec


def load():
    return joblib.load(MODELS_DIR / "vectorizer.pkl")


def extract_keywords(vec, texts: list[str], top_k: int = 5):
    X = vec.transform(texts)
    feats = vec.get_feature_names_out()
    out = []
    for i in range(X.shape[0]):
        row = X[i].toarray().ravel()
        if row.sum() == 0:
            out.append([])
            continue
        top_idx = np.argsort(row)[-top_k:][::-1]
        out.append([str(feats[j]) for j in top_idx if row[j] > 0])
    return out
