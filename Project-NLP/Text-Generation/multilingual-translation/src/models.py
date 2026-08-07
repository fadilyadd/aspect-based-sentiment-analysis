"""Dictionary-based EN->ID translator."""
from pathlib import Path
import joblib

from src.loader import EN_ID

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def train(seed: int = 42):
    joblib.dump(EN_ID, MODELS_DIR / "dictionary.pkl")
    return EN_ID


def load():
    return joblib.load(MODELS_DIR / "dictionary.pkl")


def translate(dictionary: dict, text: str) -> str:
    tokens = text.lower().split()
    out = []
    for t in tokens:
        clean = t.strip(".,!?;:")
        if clean in dictionary:
            mapped = dictionary[clean]
            if mapped:
                out.append(mapped)
        elif clean:
            out.append(f"[{clean}]")
    return " ".join(out) if out else "[untranslated]"


def score(dictionary: dict, src: str, ref_id: str) -> float:
    """Token overlap score between produced translation and reference."""
    pred_tokens = set(translate(dictionary, src).split())
    ref_tokens = set(ref_id.split())
    if not ref_tokens:
        return 0.0
    return round(len(pred_tokens & ref_tokens) / len(ref_tokens), 3)
