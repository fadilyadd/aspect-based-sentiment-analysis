"""Synthetic data loader for aspect-based sentiment analysis."""
import numpy as np
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

ASPECTS = ["service", "food", "ambiance", "price"]
SEED = 42

POS_WORDS = ["great", "excellent", "love", "amazing", "perfect", "friendly", "delicious", "cozy", "affordable", "fast", "polite", "fresh"]
NEG_WORDS = ["bad", "terrible", "hate", "rude", "slow", "cold", "dirty", "noisy", "expensive", "awful", "stale", "overpriced"]
NEU_WORDS = ["okay", "average", "normal", "standard", "typical", "regular", "usual"]


def generate(n=500, seed=SEED):
    rng = np.random.default_rng(seed)
    rows = []
    aspect_words = {
        "service": ["service", "staff", "waiter", "server", "manager"],
        "food": ["food", "dish", "meal", "taste", "menu"],
        "ambiance": ["ambiance", "atmosphere", "decor", "music", "lighting"],
        "price": ["price", "cost", "bill", "value", "charge"],
    }
    for _ in range(n):
        rating = int(rng.integers(1, 6))
        review_parts = []
        aspects_sent = {}
        for aspect in ASPECTS:
            r = rng.random()
            if rating >= 4:
                sentiment = "pos" if r < 0.8 else ("neg" if r < 0.9 else "neutral")
            elif rating <= 2:
                sentiment = "neg" if r < 0.8 else ("pos" if r < 0.9 else "neutral")
            else:
                sentiment = "neutral" if r < 0.5 else ("pos" if r < 0.75 else "neg")
            aspects_sent[aspect] = sentiment
            kw = rng.choice(aspect_words[aspect])
            if sentiment == "pos":
                w = rng.choice(POS_WORDS)
            elif sentiment == "neg":
                w = rng.choice(NEG_WORDS)
            else:
                w = rng.choice(NEU_WORDS)
            review_parts.append(f"the {kw} was {w}")
        rng.shuffle(review_parts)
        review_text = " . ".join(review_parts)
        rows.append({"review_text": review_text, "rating": rating, **aspects_sent})
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "reviews.csv", index=False)
    return df


def load_data():
    fp = DATA_DIR / "reviews.csv"
    if not fp.exists():
        df = generate()
    else:
        df = pd.read_csv(fp)
    return df
