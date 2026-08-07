"""Data loader for A/B testing converter predictor dataset."""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(data_dir: str = "data", n_samples: int = 100000, random_state: int = 42) -> tuple:
    """
    Load and preprocess the A/B testing dataset.

    If no CSV is found, generates 100K synthetic records based on typical
    A/B testing patterns from online advertising experiments.

    Returns:
        Tuple of (X, y_regression, y_classification, feature_names)
    """
    csv_path = os.path.join(data_dir, "ab_test_data.csv")

    if os.path.exists(csv_path):
        print(f"Loading data from {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        print(f"Dataset not found at {csv_path}, generating synthetic data...")
        df = _generate_synthetic(n_samples, random_state)

    # Feature columns
    feature_cols = [
        "impression_count", "click_count", "avg_bid", "avg_quality_score",
        "landing_page_score", "device_type", "traffic_source",
        "day_of_week", "hour_of_day",
    ]

    X = df[feature_cols].values.astype(np.float64)
    y_rate = df["conversion_rate"].values.astype(np.float64)
    y_binary = df["is_converting"].values.astype(np.int32)

    # Clip outliers
    for i in range(X.shape[1]):
        upper = np.percentile(X[:, i], 99)
        X[:, i] = np.clip(X[:, i], None, upper)

    print(f"Loaded {X.shape[0]} samples, {X.shape[1]} features")
    print(f"  Conversion rate: mean={y_rate.mean():.4f}, std={y_rate.std():.4f}")
    print(f"  Is converting: {y_binary.mean()*100:.2f}% positive")
    return X, y_rate, y_binary, feature_cols


def _generate_synthetic(n: int, random_state: int) -> pd.DataFrame:
    """Generate synthetic A/B testing dataset."""
    rng = np.random.RandomState(random_state)

    impression_count = rng.randint(100, 50000, size=n)
    click_count = (impression_count * rng.uniform(0.01, 0.15, size=n)).astype(int)
    click_count = np.clip(click_count, 1, impression_count)

    avg_bid = rng.uniform(0.1, 5.0, size=n)
    avg_quality_score = rng.uniform(1, 10, size=n)
    landing_page_score = rng.uniform(0, 100, size=n)
    device_type = rng.choice([0, 1, 2, 3], size=n)  # 0=desktop, 1=mobile, 2=tablet, 3=other
    traffic_source = rng.choice([0, 1, 2, 3, 4], size=n)  # 0=organic, 1=paid, 2=social, 3=email, 4=referral
    day_of_week = rng.choice(range(7), size=n)
    hour_of_day = rng.choice(range(24), size=n)

    # Base conversion rate depends on quality signals
    base_rate = (
        0.02
        + 0.01 * (avg_quality_score / 10)
        + 0.02 * (landing_page_score / 100)
        - 0.005 * (avg_bid / 5)
    )
    # Device and source effects
    device_mult = np.where(device_type == 1, 1.3, 1.0)  # mobile boost
    source_mult = np.where(traffic_source == 0, 1.2,
                           np.where(traffic_source == 1, 0.9, 1.0))
    # Time effects (weekends + evening boost)
    time_mult = np.where(day_of_week >= 5, 1.15, 1.0)
    hour_mult = np.where((hour_of_day >= 9) & (hour_of_day <= 20), 1.1, 0.9)

    conversion_rate = base_rate * device_mult * source_mult * time_mult * hour_mult
    conversion_rate = np.clip(conversion_rate, 0.001, 0.5)
    conversion_rate += rng.normal(0, 0.01, size=n)
    conversion_rate = np.clip(conversion_rate, 0.0, 0.5)

    conversion_count = (click_count * conversion_rate).astype(int)
    is_converting = (conversion_count > 0).astype(int)

    return pd.DataFrame({
        "impression_count": impression_count,
        "click_count": click_count,
        "avg_bid": avg_bid,
        "avg_quality_score": avg_quality_score,
        "landing_page_score": landing_page_score,
        "device_type": device_type,
        "traffic_source": traffic_source,
        "day_of_week": day_of_week,
        "hour_of_day": hour_of_day,
        "conversion_rate": conversion_rate,
        "is_converting": is_converting,
    })


def get_feature_names() -> list:
    return [
        "impression_count", "click_count", "avg_bid", "avg_quality_score",
        "landing_page_score", "device_type", "traffic_source",
        "day_of_week", "hour_of_day",
    ]
