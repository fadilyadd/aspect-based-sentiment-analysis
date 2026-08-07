"""Speech-to-text transcription: random forest maps audio features to text categories."""
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Synthesized text categories — mfcc features mapped to one of these
TEXT_CATEGORIES = [
    "hello world", "good morning", "thank you", "see you later",
    "how are you", "i love you", "have a nice day", "yes please",
    "no thanks", "goodbye", "welcome home", "what is your name",
]


def train(X: np.ndarray, y: np.ndarray, seed: int = 42):
    rf = RandomForestClassifier(n_estimators=100, random_state=seed)
    rf.fit(X, y)
    joblib.dump(rf, MODELS_DIR / "rf.pkl")
    return rf


def load():
    return joblib.load(MODELS_DIR / "rf.pkl")


def predict_text(rf, features: list[float]) -> dict:
    arr = np.array(features).reshape(1, -1)
    pred = rf.predict(arr)[0]
    proba = rf.predict_proba(arr)[0]
    return {
        "transcription": str(pred),
        "confidence": round(float(np.max(proba)), 3),
        "top_3": [str(c) for c in rf.classes_[np.argsort(proba)[-3:][::-1]]],
    }
