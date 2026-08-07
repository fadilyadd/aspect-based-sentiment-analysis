"""Sentence similarity: TF-IDF cosine + RandomForestRegressor."""
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def train(s1: list[str], s2: list[str], scores: list[float], seed: int = 42):
    vec = TfidfVectorizer(max_features=400, ngram_range=(1, 2))
    vec.fit(s1 + s2)
    V1, V2 = vec.transform(s1), vec.transform(s2)
    sim = cosine_similarity(V1, V2).diagonal().reshape(-1, 1)
    def shared(a, b):
        wa, wb = set(a.lower().split()), set(b.lower().split())
        return len(wa & wb) / max(1, len(wa | wb))
    shr = np.array([shared(a, b) for a, b in zip(s1, s2)]).reshape(-1, 1)
    X = np.hstack([sim, shr])
    rf = RandomForestRegressor(n_estimators=80, random_state=seed)
    rf.fit(X, scores)
    joblib.dump(vec, MODELS_DIR / "vectorizer.pkl")
    joblib.dump(rf, MODELS_DIR / "rf.pkl")
    return vec, rf


def load():
    return joblib.load(MODELS_DIR / "vectorizer.pkl"), joblib.load(MODELS_DIR / "rf.pkl")


def _featurize(vec, s1, s2):
    V1, V2 = vec.transform(s1), vec.transform(s2)
    sim = cosine_similarity(V1, V2).diagonal().reshape(-1, 1)
    def shared(a, b):
        wa, wb = set(a.lower().split()), set(b.lower().split())
        return len(wa & wb) / max(1, len(wa | wb))
    shr = np.array([shared(a, b) for a, b in zip(s1, s2)]).reshape(-1, 1)
    return np.hstack([sim, shr])


def predict(s1: list[str], s2: list[str]) -> list[dict]:
    vec, rf = load()
    X = _featurize(vec, s1, s2)
    preds = rf.predict(X)
    return [{"sentence1": a, "sentence2": b, "similarity": round(float(p), 3)}
            for a, b, p in zip(s1, s2, preds)]


def rmse(s1, s2, scores) -> float:
    vec, rf = load()
    X = _featurize(vec, s1, s2)
    preds = rf.predict(X)
    return round(float(np.sqrt(mean_squared_error(scores, preds))), 4)
