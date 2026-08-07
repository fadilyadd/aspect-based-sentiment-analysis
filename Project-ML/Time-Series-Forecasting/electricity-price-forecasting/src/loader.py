"""Data loader for Electricity Price Forecasting."""
import numpy as np
import pandas as pd

FEATURE_COLS = ['hour', 'day_of_week', 'month', 'temperature', 'humidity', 'demand']
TARGET_COL = 'price'


def load_synthetic(n_samples=500, seed=42):
    rng = np.random.default_rng(seed)
    hour = rng.integers(0, 24, size=n_samples)
    dow = rng.integers(0, 7, size=n_samples)
    month = rng.integers(1, 13, size=n_samples)
    temp = rng.normal(22, 8, n_samples)
    hum = rng.normal(60, 15, n_samples)
    demand = rng.normal(4000, 1200, n_samples)
    price = (0.05 * demand
             + 0.8 * temp * (hour > 18).astype(float)
             + 2.0 * (hour >= 9) * (hour <= 21)
             + 0.5 * (dow >= 5) * demand * -0.2
             + rng.normal(0, 20, n_samples))
    df = pd.DataFrame({
        'hour': hour, 'day_of_week': dow, 'month': month,
        'temperature': np.clip(temp, -10, 45),
        'humidity': np.clip(hum, 0, 100),
        'demand': np.clip(demand, 500, 10000),
        'price': price
    })
    return df


def get_train_test(df, target_col=TARGET_COL):
    from sklearn.model_selection import train_test_split
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=0.2, random_state=42)
