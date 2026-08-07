"""Synthetic data loader for topic modeling."""
import numpy as np
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

VOCAB = {
    "tech": ["software", "computer", "algorithm", "data", "cloud", "developer", "code", "system"],
    "health": ["doctor", "patient", "medicine", "hospital", "treatment", "disease", "health", "clinic"],
    "business": ["market", "company", "stock", "revenue", "profit", "investor", "trade", "growth"],
    "sports": ["team", "game", "score", "player", "match", "tournament", "coach", "win"],
    "entertainment": ["movie", "music", "actor", "film", "concert", "show", "celebrity", "song"],
}


def generate(n_per_topic: int = 60, seed: int = 42):
    rng = np.random.default_rng(seed)
    docs = []
    for topic, words in VOCAB.items():
        for _ in range(n_per_topic):
            n_words = rng.integers(8, 20)
            picked = rng.choice(words, size=min(n_words, len(words)), replace=True)
            extra = rng.choice(words, size=n_words - len(picked), replace=True)
            tokens = list(picked) + list(extra)
            rng.shuffle(tokens)
            docs.append(" ".join(tokens))
    rng.shuffle(docs)
    df = pd.DataFrame({"doc_id": range(len(docs)), "doc_text": docs})
    df.to_csv(DATA_DIR / "documents.csv", index=False)
    return df["doc_text"].tolist()


def load_data():
    fp = DATA_DIR / "documents.csv"
    if not fp.exists():
        return generate()
    df = pd.read_csv(fp)
    return df["doc_text"].tolist()
