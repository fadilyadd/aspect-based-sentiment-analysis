"""Paraphrase detection: TF-IDF cosine + RandomForest."""
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def train(s1: list[str], s2: list[str], y: list[int], seed: int = 42):
    vec = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    vec.fit(s1 + s2)
    V1 = vec.transform(s1); V2 = vec.transform(s2)
    sim = cosine_similarity(V1, V2).diagonal().reshape(-1, 1)
    # additional features: shared-word ratio, length diff
    def shared(a, b):
        wa, wb = set(a.lower().split()), set(b.lower().split())
        return len(wa & wb) / max(1, len(wa | wb))
    shr = np.array([shared(a, b) for a, b in zip(s1, s2)]).reshape(-1, 1)
    ldiff = np.array([abs(len(a) - len(b)) for a, b in zip(s1, s2)]).reshape(-1, 1)
    X = np.hstack([sim, shr, ldiff])
    rf = RandomForestClassifier(n_estimators=80, random_state=seed)
    rf.fit(X, y)
    joblib.dump(vec, MODELS_DIR / "vectorizer.pkl")
    joblib.dump(rf, MODELS_DIR / "rf.pkl")
    return vec, rf


def load():
    return joblib.load(MODELS_DIR / "vectorizer.pkl"), joblib.load(MODELS_DIR / "rf.pkl")


def _featurize(vec, s1: list[str], s2: list[str]):
    V1 = vec.transform(s1); V2 = vec.transform(s2)
    sim = cosine_similarity(V1, V2).diagonal().reshape(-1, 1)
    def shared(a, b):
        wa, wb = set(a.lower().split()), set(b.lower().split())
        return len(wa & wb) / max(1, len(wa | wb))
    shr = np.array([shared(a, b) for a, b in zip(s1, s2)]).reshape(-1, 1)
    ldiff = np.array([abs(len(a) - len(b)) for a, b in zip(s1, s2)]).reshape(-1, 1)
    return np.hstack([sim, shr, ldiff])


def predict(s1: list[str], s2: list[str]) -> list[dict]:
    vec, rf = load()
    X = _featurize(vec, s1, s2)
    preds = rf.predict(X)
    probs = rf.predict_proba(X)[:, 1]
    return [{"sentence1": a, "sentence2": b, "label": "similar" if int(p) else "dissimilar",
             "confidence": round(float(prob if p else 1 - prob), 2)}
            for a, b, p, prob in zip(s1, s2, preds, probs)]


def accuracy(s1, s2, y) -> float:
    vec, rf = load()
    X = _featurize(vec, s1, s2)
    return round(float((rf.predict(X) == np.array(y)).mean()), 3)
