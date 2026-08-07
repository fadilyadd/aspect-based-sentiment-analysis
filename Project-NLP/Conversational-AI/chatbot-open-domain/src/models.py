"""Open-domain chatbot: TF-IDF + cosine similarity over intents."""
from pathlib import Path
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def train(df, seed=42):
    """Build intent centroids from queries + intent -> responses map."""
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    queries = df["user_query"].astype(str).tolist()
    X = vec.fit_transform(queries)

    intent_to_idx = {}
    for intent in df["intent"].unique():
        mask = (df["intent"] == intent).values
        intent_to_idx[intent] = np.where(mask)[0]

    joblib.dump(vec, MODELS_DIR / "vectorizer.pkl")
    joblib.dump({"X": X, "queries": queries, "responses": df["bot_response"].tolist(), "intents": df["intent"].tolist(), "intent_to_idx": intent_to_idx}, MODELS_DIR / "index.pkl")
    return vec


def load():
    vec = joblib.load(MODELS_DIR / "vectorizer.pkl")
    idx = joblib.load(MODELS_DIR / "index.pkl")
    return vec, idx


def predict(vec, idx_data, queries):
    Xq = vec.transform(queries)
    X = idx_data["X"]
    sims = cosine_similarity(Xq, X)
    out = []
    for i, q in enumerate(queries):
        best = int(np.argmax(sims[i]))
        score = float(sims[i][best])
        out.append({
            "user_query": q,
            "matched_query": idx_data["queries"][best],
            "intent": idx_data["intents"][best],
            "bot_response": idx_data["responses"][best],
            "score": round(score, 3),
        })
    return out