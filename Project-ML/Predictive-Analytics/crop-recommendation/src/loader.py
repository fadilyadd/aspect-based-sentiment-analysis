"""Data loader for Crop Recommendation."""
import numpy as np
import pandas as pd

CROP_TYPES = ['wheat', 'corn', 'rice', 'cotton', 'soybean', 'sugarcane']
FEATURE_COLS = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
TARGET_COL = 'crop_type'


def load_synthetic(n_samples=1000, seed=42):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, len(CROP_TYPES), size=n_samples)
    base = np.column_stack([
        rng.normal(80, 30, n_samples),   # N
        rng.normal(45, 20, n_samples),   # P
        rng.normal(40, 18, n_samples),    # K
        rng.normal(25, 5, n_samples),     # temperature
        rng.normal(65, 15, n_samples),    # humidity
        rng.normal(6.5, 1, n_samples),    # ph
        rng.normal(150, 60, n_samples),   # rainfall
    ])
    for i in range(len(CROP_TYPES)):
        mask = labels == i
        base[mask, 0] += i * 5
        base[mask, 3] += (i % 3 - 1) * 3
    base = np.clip(base, 0, None)
    df = pd.DataFrame(base, columns=FEATURE_COLS)
    df[TARGET_COL] = [CROP_TYPES[l] for l in labels]
    return df


def load_real():
    url = 'https://raw.githubusercontent.com/YBI-Foundation/Dataset/refs/heads/main/Crop%20Recommendation%20and%20Crop%20Production%20data%20analysis%20dataset.csv'
    df = pd.read_csv(url)
    target_col = 'label' if 'label' in df.columns else TARGET_COL
    feat_cols = [c for c in FEATURE_COLS if c in df.columns]
    return df[feat_cols + [target_col]]


def get_train_test(df, target_col=TARGET_COL):
    from sklearn.model_selection import train_test_split
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
