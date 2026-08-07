"""Data loader: synthetic image quality data."""
import numpy as np
import pandas as pd


def load_data(seed=42):
    """Generate 500 synthetic image quality records with scores 0-100."""
    rng = np.random.default_rng(seed)
    n = 500

    sharpness = rng.uniform(20, 100, n)
    contrast = rng.uniform(20, 100, n)
    brightness = rng.uniform(20, 100, n)
    colorfulness = rng.uniform(10, 100, n)
    noise_level = rng.uniform(0, 30, n)
    resolution = rng.integers(480, 4096, n)

    # Quality score is a weighted combination with noise
    quality = (
        sharpness * 0.20 +
        contrast * 0.15 +
        brightness * 0.10 +
        colorfulness * 0.15 +
        (100 - noise_level) * 0.25 +
        (resolution / 4096) * 100 * 0.15
    ) + rng.normal(0, 5, n)
    quality_score = np.clip(quality, 0, 100).round(1)

    df = pd.DataFrame({
        "sharpness": sharpness.round(2),
        "contrast": contrast.round(2),
        "brightness": brightness.round(2),
        "colorfulness": colorfulness.round(2),
        "noise_level": noise_level.round(2),
        "resolution": resolution,
        "quality_score": quality_score,
    })
    return df
