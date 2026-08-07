"""Transliteration model: re-uses loader.apply_transliteration; score against gold."""
from pathlib import Path
import numpy as np
import joblib
from src.loader import apply_transliteration

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def train(en_words, id_words, seed: int = 42):
    # No model fit; rule-based. Cache size for completeness.
    joblib.dump({"size": len(en_words)}, MODELS_DIR / "trans_meta.pkl")


def load():
    return None


def predict(en_words: list[str]) -> list[dict]:
    return [{"english": w, "indonesian": apply_transliteration(w)} for w in en_words]


def accuracy(en_words, id_words) -> float:
    """Char-level accuracy: fraction of chars in pred that match gold (ignoring inserts)."""
    correct = total = 0
    for en, gold in zip(en_words, id_words):
        pred = apply_transliteration(en)
        # align with edit distance; simpler: count matching chars in same position up to min len
        m = min(len(pred), len(gold))
        for i in range(m):
            if pred[i] == gold[i]:
                correct += 1
            total += 1
        total += abs(len(pred) - len(gold))
    return round(correct / max(1, total), 3)
