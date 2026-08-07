import numpy as np, pandas as pd, os

def generate_synthetic():
    np.random.seed(42)
    n = 6497
    # Wine quality distribution roughly matching real data
    quality_probs = {3: 0.005, 4: 0.03, 5: 0.35, 6: 0.40, 7: 0.16, 8: 0.045, 9: 0.01}
    qualities = list(quality_probs.keys())
    probs = list(quality_probs.values())
    quality = np.random.choice(qualities, n, p=probs)

    df = pd.DataFrame()
    df['quality'] = quality

    # Feature ranges based on real wine chemistry
    df['fixed_acidity'] = np.clip(quality * 0.8 + np.random.normal(6.5, 1.2, n), 3, 16)
    df['volatile_acidity'] = np.clip((10 - quality) * 0.25 + np.random.normal(0.3, 0.15, n), 0.05, 1.5)
    df['citric_acid'] = np.clip(quality * 0.05 + np.random.normal(0.3, 0.15, n), 0, 1.5)
    df['residual_sugar'] = np.clip(np.random.gamma(2, 3, n) + 1, 0.5, 30)
    df['chlorides'] = np.clip(np.random.exponential(0.06, n) + 0.02, 0.01, 0.5)
    df['free_sulfur_dioxide'] = np.clip(np.random.gamma(4, 12, n), 1, 120)
    df['total_sulfur_dioxide'] = np.clip(df['free_sulfur_dioxide'] + np.random.gamma(3, 40, n), 10, 300)
    df['density'] = np.clip(0.995 + np.random.normal(0, 0.002, n) - quality * 0.0002, 0.987, 1.005)
    df['pH'] = np.clip(3.2 + np.random.normal(0, 0.15, n) + quality * 0.02, 2.5, 4.2)
    df['sulphates'] = np.clip(np.random.gamma(2, 0.3, n) + 0.2, 0.2, 1.5)
    df['alcohol'] = np.clip(quality * 0.8 + np.random.normal(10.5, 1.5, n), 8, 15)

    return df

def load_data():
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'dataset.csv')
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        df = generate_synthetic()
        os.makedirs(os.path.join(os.path.dirname(__file__), 'data'), exist_ok=True)
        df.to_csv(data_path, index=False)

    target_col = 'quality'
    feature_cols = [
        'fixed_acidity','volatile_acidity','citric_acid','residual_sugar',
        'chlorides','free_sulfur_dioxide','total_sulfur_dioxide','density',
        'pH','sulphates','alcohol'
    ]
    X = df[feature_cols]
    y = df[target_col]
    return X, y, feature_cols
