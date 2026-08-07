"""Multilingual intent recognition using TF-IDF + MultiOutputClassifier."""
from pathlib import Path
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

INTENTS = ["greeting", "booking", "info_request", "complaint", "thanks", "goodbye"]
LANGUAGES = ["id", "en", "fr", "es"]


def train(queries: list[str], intents: list[str], languages: list[str], seed: int = 42):
    vec = TfidfVectorizer(max_features=300, ngram_range=(1, 2))
    X = vec.fit_transform(queries)
    Y = np.column_stack([intents, languages])
    rf = MultiOutputClassifier(RandomForestClassifier(n_estimators=50, random_state=seed))
    rf.fit(X, Y)
    joblib.dump(vec, MODELS_DIR / "vec.pkl")
    joblib.dump(rf, MODELS_DIR / "rf.pkl")
    return vec, rf


def load():
    vec = joblib.load(MODELS_DIR / "vec.pkl")
    rf = joblib.load(MODELS_DIR / "rf.pkl")
    return vec, rf


def predict(queries: list[str], vec, rf) -> list[dict]:
    X = vec.transform(queries)
    preds = rf.predict(X)
    out = []
    for i, q in enumerate(queries):
        intent_idx = INTENTS.index(preds[i][0]) if preds[i][0] in INTENTS else 0
        lang_idx = LANGUAGES.index(preds[i][1]) if preds[i][1] in LANGUAGES else 0
        # Per-output probability from underlying RF
        proba0 = rf.estimators_[0].predict_proba(X[i])[0]
        proba1 = rf.estimators_[1].predict_proba(X[i])[0]
        out.append({
            "query": q,
            "intent": str(preds[i][0]),
            "intent_id": intent_idx,
            "language": str(preds[i][1]),
            "language_code": str(preds[i][1]),
            "intent_confidence": round(float(np.max(proba0)), 3),
            "language_confidence": round(float(np.max(proba1)), 3),
        })
    return out


def accuracy_per_output(rf, X, Y_true):
    preds = rf.predict(X)
    intent_acc = float(np.mean(preds[:, 0] == Y_true[:, 0]))
    lang_acc = float(np.mean(preds[:, 1] == Y_true[:, 1]))
    return {"intent_accuracy": round(intent_acc, 3), "language_accuracy": round(lang_acc, 3)}