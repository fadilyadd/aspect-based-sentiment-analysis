"""Load abalone data."""
import numpy as np
import os


def rings_to_class(rings):
    """Convert ring count to age class."""
    if rings <= 5:
        return 0  # Young
    elif rings <= 10:
        return 1  # Mature
    else:
        return 2  # Old


def load_data(n_samples=4177, seed=42):
    """Generate synthetic abalone data.
    
    Features: Sex(0=M,1=F,2=I), Length, Diameter, Height, Whole_weight,
              Shucked_weight, Viscera_weight, Shell_weight
    Target: rings -> age class (0=Young, 1=Mature, 2=Old)
    """
    rng = np.random.RandomState(seed)
    
    # Generate sex
    sex = rng.choice([0, 1, 2], size=n_samples, p=[0.35, 0.35, 0.30])
    
    # Ring distributions per sex (realistic ranges)
    ring_params = {
        0: (9, 3.5),   # Male: mean, std
        1: (10, 4.0),  # Female: mean, std
        2: (6, 3.0),   # Infant: mean, std (younger)
    }
    
    rings = np.zeros(n_samples)
    for s in [0, 1, 2]:
        mask = sex == s
        mean, std = ring_params[s]
        rings[mask] = mean + rng.randn(mask.sum()) * std
    rings = np.clip(rings, 1, 28).astype(int)
    
    # Physical measurements correlated with rings
    def make_features(rings, sex):
        n = len(rings)
        base = rings * 0.03 + 0.1
        length = base + rng.rand(n) * 0.05
        diameter = length * (0.85 + rng.rand(n) * 0.1)
        height = length * (0.3 + rng.rand(n) * 0.15)
        whole_weight = rings * 0.04 + rng.rand(n) * 0.1
        shucked_weight = whole_weight * (0.4 + rng.rand(n) * 0.1)
        viscera_weight = whole_weight * (0.1 + rng.rand(n) * 0.05)
        shell_weight = whole_weight * (0.15 + rng.rand(n) * 0.05)
        return np.column_stack([length, diameter, height, whole_weight,
                                shucked_weight, viscera_weight, shell_weight])
    
    features = make_features(rings, sex)
    X = np.column_stack([sex, features])
    y = np.array([rings_to_class(r) for r in rings])
    return X, y


def load_real_data():
    """Try to load real UCI abalone data."""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data"
    try:
        import urllib.request
        import pandas as pd
        from io import StringIO
        path = os.path.join(os.path.dirname(__file__), "..", "abalone_raw.csv")
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)
        df = pd.read_csv(path, header=None,
            names=["Sex","Length","Diameter","Height","Whole_weight",
                   "Shucked_weight","Viscera_weight","Shell_weight","Rings"])
        sex_map = {'M': 0, 'F': 1, 'I': 2}
        df['Sex_enc'] = df['Sex'].map(sex_map)
        X = df[['Sex_enc','Length','Diameter','Height','Whole_weight',
                'Shucked_weight','Viscera_weight','Shell_weight']].values
        y = np.array([rings_to_class(r) for r in df['Rings'].values])
        return X, y
    except Exception as e:
        return None, None


def get_feature_names():
    return ["Sex", "Length", "Diameter", "Height", "Whole_weight",
            "Shucked_weight", "Viscera_weight", "Shell_weight"]
