"""Load banknote authentication data."""
import numpy as np


def load_data(n_samples=1372, seed=42):
    """Generate synthetic banknote data.
    
    Features: variance, skewness, curtosis, entropy
    Target: 0=real, 1=fake
    """
    rng = np.random.RandomState(seed)
    
    # Real banknotes: ~55%, fake: ~45%
    n_real = int(n_samples * 0.55)
    n_fake = n_samples - n_real
    
    # Real banknotes: more uniform, centered distributions
    real = np.column_stack([
        rng.randn(n_real) * 1.5 + 0.5,      # variance: centered positive
        rng.randn(n_real) * 2.0 - 1.0,       # skewness
        rng.randn(n_real) * 2.5 + 1.0,       # curtosis
        rng.randn(n_real) * 0.8 - 0.3,       # entropy
    ])
    
    # Fake banknotes: different distributions
    fake = np.column_stack([
        rng.randn(n_fake) * 2.0 - 1.5,       # variance: centered negative
        rng.randn(n_fake) * 3.0 + 2.5,       # skewness: higher
        rng.randn(n_fake) * 3.5 - 3.0,       # curtosis: lower
        rng.randn(n_fake) * 1.2 + 0.8,       # entropy: higher
    ])
    
    X = np.vstack([real, fake])
    y = np.array([0] * n_real + [1] * n_fake)
    
    # Shuffle
    idx = rng.permutation(n_samples)
    return X[idx], y[idx]


def get_feature_names():
    return ["variance", "skewness", "curtosis", "entropy"]
