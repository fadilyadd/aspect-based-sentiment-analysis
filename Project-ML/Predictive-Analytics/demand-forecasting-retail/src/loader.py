"""Data loader: synthetic retail demand data."""
import numpy as np
import pandas as pd


def load_data(seed=42):
    """Generate 500 synthetic retail sales records."""
    rng = np.random.default_rng(seed)
    n = 500

    store_id = rng.integers(1, 11, n)  # 10 stores
    day_of_week = rng.integers(0, 7, n)  # 0=Mon, 6=Sun
    month = rng.integers(1, 13, n)
    is_holiday = rng.integers(0, 2, n)  # 0 or 1
    promotion = rng.integers(0, 2, n)  # 0 or 1
    competitor_price = rng.uniform(5, 50, n).round(2)

    # Base sales with feature effects
    base = 800
    sales = (
        base
        + store_id * 20
        + np.where(day_of_week >= 5, 300, 0)  # weekend boost
        + np.where(is_holiday == 1, 500, 0)   # holiday boost
        + np.where(promotion == 1, 200, 0)    # promo boost
        - competitor_price * 5
        + rng.normal(0, 50, n)
    )
    # Seasonal: higher in months 10-12 (holiday shopping)
    sales += 150 * np.where((month >= 10), 1, 0)
    sales = np.clip(np.round(sales), 100, 5000).astype(float)

    df = pd.DataFrame({
        "store_id": store_id,
        "day_of_week": day_of_week,
        "month": month,
        "is_holiday": is_holiday,
        "promotion": promotion,
        "competitor_price": competitor_price,
        "sales": sales,
    })
    return df
