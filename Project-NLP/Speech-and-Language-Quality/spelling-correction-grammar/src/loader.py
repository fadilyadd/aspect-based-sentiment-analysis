"""Synthetic misspelled-corrected sentence pairs."""
import numpy as np
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# (misspelled, corrected) — small synthetic set
PAIRS = [
    ("I havv a dreem", "I have a dream"),
    ("She is beutiful", "She is beautiful"),
    ("The qick brown fox", "The quick brown fox"),
    ("I liek to code", "I like to code"),
    ("Ths is a tst", "This is a test"),
    ("You are righ", "You are right"),
    ("Its a nice day", "It's a nice day"),
    ("I want to ga home", "I want to go home"),
    ("They ar my frinds", "They are my friends"),
    ("We wil com bak", "We will come back"),
    ("The cat is on the tabel", "The cat is on the table"),
    ("I have a gud idea", "I have a good idea"),
    ("She is very beutiful", "She is very beautiful"),
    ("He is a docter", "He is a doctor"),
    ("The weathr is nice", "The weather is nice"),
    ("I am stuyding", "I am studying"),
    ("This is importnt", "This is important"),
    ("I ned hel", "I need help"),
    ("Where are you goin", "Where are you going"),
    ("I dont undrstand", "I don't understand"),
]


def generate(seed: int = 42):
    return PAIRS


def load_data():
    fp = DATA_DIR / "spelling_pairs.csv"
    if fp.exists():
        df = pd.read_csv(fp)
        return df["misspelled"].tolist(), df["corrected"].tolist()
    miss, corr = zip(*PAIRS)
    pd.DataFrame({"misspelled": miss, "corrected": corr}).to_csv(fp, index=False)
    return list(miss), list(corr)
