"""Synthetic data loader for legal document classification."""
import numpy as np
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = ["contract", "regulation", "ruling", "agreement"]
SEED = 42

VOCAB = {
    "contract": ["party", "obligation", "consideration", "performance", "breach", "warranty", "indemnity", "term"],
    "regulation": ["shall", "compliance", "authority", "provision", "enforce", "penalty", "directive", "subsection"],
    "ruling": ["court", "plaintiff", "defendant", "judgment", "appeal", "evidence", "testimony", "verdict"],
    "agreement": ["consensus", "mutual", "hereby", "whereas", "undersigned", "covenant", "stipulation", "witness"],
}


def generate(n_per_cat=75, seed=SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for cat in CATEGORIES:
        words = VOCAB[cat]
        for _ in range(n_per_cat):
            n = int(rng.integers(15, 30))
            picked = list(rng.choice(words, size=min(n, len(words)), replace=False))
            extra = list(rng.choice(words, size=n - len(picked), replace=True))
            tokens = picked + extra
            rng.shuffle(tokens)
            text = " ".join(tokens)
            rows.append({"doc_text": text, "category": cat})
    rng.shuffle(rows)
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "legal_docs.csv", index=False)
    return df


def load_data():
    fp = DATA_DIR / "legal_docs.csv"
    if not fp.exists():
        return generate()
    return pd.read_csv(fp)