"""Synthetic paraphrase dataset loader."""
import numpy as np
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

TOPICS = {
    "weather": ["the sky is cloudy today", "it might rain later", "the sun is shining", "weather is warm", "storm coming tonight"],
    "food":    ["i love eating pizza", "the restaurant serves pasta", "chocolate cake is good", "fresh fruits are tasty", "spicy food is nice"],
    "travel":  ["we visited paris last summer", "the flight was delayed", "hotel downtown opened", "train rides are scenic", "beach has gold sand"],
    "tech":    ["the computer runs fast", "smartphones have many apps", "internet dropped connection", "software updates available", "ai is improving"],
    "music":   ["the band played tonight", "classical music is soothing", "jazz improvisation is creative", "pop songs are catchy", "concert was sold out"],
}


def generate(n: int = 300, seed: int = 42):
    rng = np.random.RandomState(seed)
    s1, s2, label = [], [], []
    topics = list(TOPICS.keys())
    for _ in range(n):
        topic = rng.choice(topics)
        pool = TOPICS[topic]
        a, b = rng.choice(pool), rng.choice(pool)
        if a == b:
            lbl = 1  # similar
        else:
            lbl = 0 if rng.random() < 0.5 else 1
            if lbl == 0:
                other = rng.choice([t for t in topics if t != topic])
                b = rng.choice(TOPICS[other])
        s1.append(a); s2.append(b); label.append(lbl)
    df = pd.DataFrame({"sentence1": s1, "sentence2": s2, "label": label})
    df.to_csv(DATA_DIR / "pairs.csv", index=False)
    return df


def load_pairs():
    fp = DATA_DIR / "pairs.csv"
    if not fp.exists():
        df = generate()
    else:
        df = pd.read_csv(fp)
    return df["sentence1"].tolist(), df["sentence2"].tolist(), df["label"].tolist()
