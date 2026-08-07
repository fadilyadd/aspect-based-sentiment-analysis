"""Synthetic style-transfer dataset."""
import numpy as np
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

FORMAL_TEMPLATES = [
    "I would like to request your assistance regarding this matter.",
    "Please find the attached document for your review.",
    "I am writing to inform you of the upcoming meeting.",
    "We appreciate your prompt response to this inquiry.",
    "It is my pleasure to introduce our new product to you.",
]
INFORMAL_TEMPLATES = [
    "yo can you help me out with this?",
    "check out the doc i sent over",
    "hey just letting u know about the meetup",
    "thanks for getting back so fast!",
    "check this out, our new thing is here!",
]


def generate(n: int = 400, seed: int = 42):
    rng = np.random.RandomState(seed)
    rows = []
    for _ in range(n):
        if rng.random() < 0.5:
            src_style = "formal"; tgt_style = "informal"
            text = rng.choice(FORMAL_TEMPLATES)
        else:
            src_style = "informal"; tgt_style = "formal"
            text = rng.choice(INFORMAL_TEMPLATES)
        rows.append({"original_style": src_style, "target_style": tgt_style, "text": text})
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "styles.csv", index=False)
    return df


def load_styles():
    fp = DATA_DIR / "styles.csv"
    if not fp.exists():
        df = generate()
    else:
        df = pd.read_csv(fp)
    return df["text"].tolist(), df["original_style"].tolist(), df["target_style"].tolist()
