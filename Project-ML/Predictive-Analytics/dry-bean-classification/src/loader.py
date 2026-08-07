"""Load dry bean data."""
import numpy as np


def load_data(n_samples=498, seed=42):
    """Generate synthetic dry bean data.
    
    Features: Area, Perimeter, MajorAxisLength, MinorAxisLength, AspectRation,
              Eccentricity, ConvexArea, EquivDiameter
    Target: 0=Sekeli, 1=Bombay, 2=CA
    """
    rng = np.random.RandomState(seed)
    
    # 3 bean types with distinct size profiles
    # Bombay: large beans
    # Sekeli: medium-small
    # CA: small-medium
    params = {
        0: dict(area_mean=75000, area_std=12000,      # Sekeli
                peri_mean=1100, peri_std=100,
                maj_mean=350, maj_std=40,
                min_mean=220, min_std=30,
                ar_mean=0.62, ar_std=0.05,
                ecc_mean=0.77, ecc_std=0.03,
                convex_mean=78000, convex_std=13000,
                equiv_mean=310, equiv_std=30),
        1: dict(area_mean=200000, area_std=30000,     # Bombay: largest
                peri_mean=1900, peri_std=150,
                maj_mean=580, maj_std=50,
                min_mean=380, min_std=40,
                ar_mean=0.65, ar_std=0.04,
                ecc_mean=0.75, ecc_std=0.02,
                convex_mean=205000, convex_std=32000,
                equiv_mean=500, equiv_std=40),
        2: dict(area_mean=45000, area_std=8000,        # CA: smallest
                peri_mean=850, peri_std=80,
                maj_mean=280, maj_std=35,
                min_mean=170, min_std=25,
                ar_mean=0.60, ar_std=0.06,
                ecc_mean=0.78, ecc_std=0.04,
                convex_mean=47000, convex_std=9000,
                equiv_mean=240, equiv_std=25),
    }
    
    n_per = n_samples // 3
    rows = []
    for cls, p in params.items():
        for _ in range(n_per):
            row = [
                p['area_mean'] + rng.randn() * p['area_std'],
                p['peri_mean'] + rng.randn() * p['peri_std'],
                p['maj_mean'] + rng.randn() * p['maj_std'],
                p['min_mean'] + rng.randn() * p['min_std'],
                p['ar_mean'] + rng.randn() * p['ar_std'],
                p['ecc_mean'] + rng.randn() * p['ecc_std'],
                p['convex_mean'] + rng.randn() * p['convex_std'],
                p['equiv_mean'] + rng.randn() * p['equiv_std'],
            ]
            rows.append(row)
    
    remainder = n_samples - len(rows)
    std_map = {
        'area_mean': 'area_std', 'peri_mean': 'peri_std',
        'maj_mean': 'maj_std', 'min_mean': 'min_std',
        'ar_mean': 'ar_std', 'ecc_mean': 'ecc_std',
        'convex_mean': 'convex_std', 'equiv_mean': 'equiv_std',
    }
    for _ in range(remainder):
        row = []
        for k in ['area_mean', 'peri_mean', 'maj_mean', 'min_mean',
                  'ar_mean', 'ecc_mean', 'convex_mean', 'equiv_mean']:
            std_k = std_map[k]
            row.append(params[0][k] + rng.randn() * params[0][std_k])
        rows.append(row)
    
    X = np.array(rows)
    X = np.maximum(X, 1)  # ensure positive
    y = np.array([0] * n_per + [1] * n_per + [2] * n_per)
    
    # Shuffle
    idx = rng.permutation(n_samples)
    return X[idx], y[idx]


def get_feature_names():
    return ["Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
            "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter"]
