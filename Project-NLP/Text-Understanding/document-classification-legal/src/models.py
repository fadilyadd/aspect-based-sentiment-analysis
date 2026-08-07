"""Legal doc classification: TF-IDF + RandomForest."""
from pathlib import Path
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def train(df, seed=42):
    vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
    X = vec.fit_transform(df["doc_text"].astype(str))
    y = df["category"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    clf = RandomForestClassifier(n_estimators=100, random_state=seed)
    clf.fit(X_tr, y_tr)
    acc = float(clf.score(X_te, y_te))
    report = classification_report(y_te, clf.predict(X_te), output_dict=True, zero_division=0)
    joblib.dump(vec, MODELS_DIR / "vectorizer.pkl")
    joblib.dump(clf, MODELS_DIR / "clf.pkl")
    return vec, clf, acc, report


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
            "category": str(preds[i]),
            "confidence": round(float(np.max(proba[i])), 3),
            "scores": {lbl: round(float(p), 3) for lbl, p in zip(clf.classes_, proba[i])},
        })
    return out