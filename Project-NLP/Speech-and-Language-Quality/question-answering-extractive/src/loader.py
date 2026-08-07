"""Synthetic QA dataset loader."""
import numpy as np
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

PARAGRAPHS = [
    {"context": "Jakarta is the capital of Indonesia. It is located on the island of Java. The city has a population of over ten million people.",
     "answer": "Jakarta"},
    {"context": "Python is a high-level programming language created by Guido van Rossum. It emphasizes code readability.",
     "answer": "Guido van Rossum"},
    {"context": "The Eiffel Tower is located in Paris, France. It was completed in 1889 and stands at 330 meters tall.",
     "answer": "Paris, France"},
    {"context": "Mount Everest is the tallest mountain on Earth. It stands at 8,849 meters above sea level in the Himalayas.",
     "answer": "8,849 meters"},
    {"context": "The Pacific Ocean is the largest ocean on Earth. It covers more than 60 million square miles.",
     "answer": "the Pacific Ocean"},
    {"context": "Albert Einstein developed the theory of relativity. He was born in Germany in 1879.",
     "answer": "1879"},
    {"context": "Shakespeare wrote Hamlet and Romeo and Juliet. He was an English playwright born in 1564.",
     "answer": "1564"},
    {"context": "The Amazon River flows through South America. It is the largest river by discharge volume in the world.",
     "answer": "South America"},
]

QUESTIONS = [
    ("What is the capital of Indonesia?", "Jakarta"),
    ("Who created Python?", "Guido van Rossum"),
    ("Where is the Eiffel Tower located?", "Paris, France"),
    ("How tall is Mount Everest?", "8,849 meters"),
    ("What is the largest ocean?", "the Pacific Ocean"),
    ("When was Einstein born?", "1879"),
    ("When was Shakespeare born?", "1564"),
    ("Where does the Amazon flow?", "South America"),
]


def generate(n: int = 200, seed: int = 42):
    rng = np.random.RandomState(seed)
    rows = []
    for _ in range(n):
        ctx = rng.choice(PARAGRAPHS)["context"]
        q, ans = rng.choice(QUESTIONS)
        rows.append({"context": ctx, "question": q, "answer": ans})
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "qa.csv", index=False)
    return df


def load_qa():
    fp = DATA_DIR / "qa.csv"
    if not fp.exists():
        df = generate()
    else:
        df = pd.read_csv(fp)
    return df["context"].tolist(), df["question"].tolist(), df["answer"].tolist()
