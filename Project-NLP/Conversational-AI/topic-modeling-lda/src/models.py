"""Topic modeling using LDA."""
from pathlib import Path
import numpy as np
import joblib
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TOPIC_NAMES = ["tech", "health", "business", "sports", "entertainment"]


def train(X_text: list[str], n_topics: int = 5, seed: int = 42):
    vec = TfidfVectorizer(max_features=500, stop_words="english", ngram_range=(1, 2))
    X = vec.fit_transform(X_text)
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=seed, max_iter=20)
    lda.fit(X)
    joblib.dump(vec, MODELS_DIR / "vectorizer.pkl")
    joblib.dump(lda, MODELS_DIR / "lda.pkl")
    return vec, lda


def load():
    vec = joblib.load(MODELS_DIR / "vectorizer.pkl")
    lda = joblib.load(MODELS_DIR / "lda.pkl")
    return vec, lda


def predict_topics(vec, lda, texts: list[str]) -> list[dict]:
    X = vec.transform(texts)
    dist = lda.transform(X)
    out = []
    for i, d in enumerate(dist):
        top = int(np.argmax(d))
        out.append({
            "text_preview": texts[i][:80],
            "dominant_topic": TOPIC_NAMES[top],
            "topic_id": top,
            "distribution": {TOPIC_NAMES[k]: round(float(d[k]), 2) for k in range(len(d))},
        })
    return out


def get_top_words(lda, vec, n_words: int = 5) -> dict:
    feats = vec.get_feature_names_out()
    out = {}
    for k in range(lda.n_components):
        top_idx = np.argsort(lda.components_[k])[-n_words:][::-1]
        out[TOPIC_NAMES[k]] = [str(feats[i]) for i in top_idx]
    return out


def approximate_coherence(lda, vec) -> float:
    """Topic coherence approximation: average pairwise word similarity within topics."""
    feats = vec.get_feature_names_out()
    X = vec.transform([" ".join(feats)]).toarray()[0]
    coherences = []
    for k in range(lda.n_components):
        top_idx = np.argsort(lda.components_[k])[-10:]
        vecs = X[top_idx]
        if len(vecs) > 1:
            sim = float(np.mean([vecs[i] * vecs[j] for i in range(len(vecs)) for j in range(i + 1, len(vecs))]))
            coherences.append(sim)
    return round(float(np.mean(coherences)) if coherences else 0.0, 4)
