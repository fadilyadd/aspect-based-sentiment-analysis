"""Synthetic audio features (mfcc-like)."""
import numpy as np
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

N_FEATURES = 39  # 13 mfcc means + 13 stds + 13 delta1


def generate(n_samples: int = 200, seed: int = 42):
    from src.models import TEXT_CATEGORIES
    rng = np.random.default_rng(seed)
    n_classes = len(TEXT_CATEGORIES)
    X = []
    y = []
    for i in range(n_samples):
        class_idx = i % n_classes
        # Each class has a distinct feature mean
        base = np.array([class_idx * 0.5 + j * 0.3 for j in range(N_FEATURES)])
        feats = base + rng.normal(0, 0.5, N_FEATURES)
        X.append(feats)
        y.append(TEXT_CATEGORIES[class_idx])
    return np.array(X), np.array(y)


def load_data():
    fp = DATA_DIR / "audio_features.csv"
    if fp.exists():
        df = pd.read_csv(fp)
        target = df.columns[-1]
        X = df.iloc[:, :-1].values
        y = df[target].values
        return X, y
    X, y = generate()
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    df["transcription"] = y
    df.to_csv(fp, index=False)
    return X, y
