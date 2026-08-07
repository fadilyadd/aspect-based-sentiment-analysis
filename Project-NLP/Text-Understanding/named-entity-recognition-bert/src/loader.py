"""Synthetic NER data loader (rule-based entity tagging)."""
import numpy as np
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

PER = ["John", "Mary", "Alice", "Bob", "Sarah", "David", "Emma", "Michael", "Lisa", "James"]
LOC = ["Jakarta", "Tokyo", "London", "Paris", "New York", "Sydney", "Berlin", "Singapore", "Bangkok", "Seoul"]
ORG = ["Google", "Microsoft", "Apple", "IBM", "Tesla", "Amazon", "Facebook", "Netflix", "Toyota", "Samsung"]
MISC = ["COVID", "AI", "iPhone", "Python", "Java", "Bitcoin", "Olympics", "NATO", "UN", "EU"]

TEMPLATES = [
    "{PER} works at {ORG} in {LOC}.",
    "{LOC} hosted a meeting with {PER} from {ORG}.",
    "{PER} and {PER} visited {LOC} to discuss {MISC}.",
    "{ORG} announced that {PER} will lead the {MISC} project in {LOC}.",
    "In {LOC}, {PER} met with representatives from {ORG} regarding {MISC}.",
]


def generate(n: int = 200, seed: int = 42):
    rng = np.random.RandomState(seed)
    rows = []
    for _ in range(n):
        tpl = rng.choice(TEMPLATES)
        sent = (tpl.replace("{PER}", rng.choice(PER))
                    .replace("{LOC}", rng.choice(LOC))
                    .replace("{ORG}", rng.choice(ORG))
                    .replace("{MISC}", rng.choice(MISC)))
        rows.append({"sentence_id": len(rows), "sentence_text": sent})
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "sentences.csv", index=False)
    return df


def load_sentences():
    fp = DATA_DIR / "sentences.csv"
    if not fp.exists():
        df = generate()
    else:
        df = pd.read_csv(fp)
    return df["sentence_text"].tolist()
