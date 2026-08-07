"""Data loader for Energy Efficiency Buildings."""
import numpy as np
import pandas as pd

FEATURE_COLS = ['relative_compactness', 'surface_area', 'wall_area', 'roof_area',
                'overall_height', 'orientation', 'glazing_area', 'glazing_area_distribution']
TARGET_COLS = ['heating_load', 'cooling_load']


def load_synthetic(n_samples=500, seed=42):
    rng = np.random.default_rng(seed)
    rc = rng.uniform(0.5, 1.0, n_samples)
    sa = 800 / rc + rng.normal(0, 20, n_samples)
    wa = rng.uniform(200, 420, n_samples)
    ra = rng.uniform(80, 220, n_samples)
    oh = rng.uniform(2.5, 7.5, n_samples)
    ori = rng.integers(2, 5, size=n_samples)
    ga = rng.uniform(0, 0.4, n_samples)
    gad = rng.integers(0, 5, size=n_samples)
    sa = np.clip(sa, 500, 1000)
    heating = (0.3 * rc * 100 + 0.2 * oh * 50 + 0.3 * ga * 200
               + 0.1 * wa + rng.normal(0, 5, n_samples))
    cooling = (0.4 * rc * 100 + 0.3 * oh * 60 + 0.2 * ga * 250
               + 0.1 * sa + rng.normal(0, 8, n_samples))
    df = pd.DataFrame({
        'relative_compactness': rc,
        'surface_area': sa,
        'wall_area': wa,
        'roof_area': ra,
        'overall_height': oh,
        'orientation': ori,
        'glazing_area': ga,
        'glazing_area_distribution': gad,
        'heating_load': np.clip(heating, 0, 50),
        'cooling_load': np.clip(cooling, 0, 50)
    })
    return df


def get_train_test(df, target_cols=TARGET_COLS):
    from sklearn.model_selection import train_test_split
    X = df.drop(columns=target_cols)
    y = df[target_cols]
    return train_test_split(X, y, test_size=0.2, random_state=42)
