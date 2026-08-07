"""Data loader for energy consumption forecasting dataset."""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(data_dir: str = "data", n_samples: int = 50000, random_state: int = 42) -> tuple:
    """
    Load and preprocess the household power consumption dataset.

    If the UCI dataset is not found, generates synthetic data that mirrors
    the schema of the original dataset.

    Returns:
        Tuple of (X, y, feature_names)
    """
    csv_path = os.path.join(data_dir, "household_power_consumption.csv")

    if os.path.exists(csv_path):
        print(f"Loading data from {csv_path}")
        df = pd.read_csv(csv_path, sep=";", low_memory=False)
    else:
        print(f"Dataset not found at {csv_path}, generating synthetic data...")
        df = _generate_synthetic(data_dir, n_samples, random_state)

    # Preprocess
    for col in [
        "Global_active_power", "Global_reactive_power", "Voltage",
        "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna()

    # Feature columns
    feature_cols = [
        "Global_reactive_power", "Voltage", "Global_intensity",
        "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
    ]
    # Add temporal features if date/time available
    if "Datetime" in df.columns:
        df["hour"] = pd.to_datetime(df["Datetime"], errors="coerce").dt.hour.fillna(12)
        df["day_of_week"] = pd.to_datetime(df["Datetime"], errors="coerce").dt.dayofweek.fillna(3)
        df["month"] = pd.to_datetime(df["Datetime"], errors="coerce").dt.month.fillna(6)
        feature_cols += ["hour", "day_of_week", "month"]
    elif "Date" in df.columns and "Time" in df.columns:
        try:
            dt = pd.to_datetime(df["Date"] + " " + df["Time"], errors="coerce")
            df["hour"] = dt.dt.hour.fillna(12)
            df["day_of_week"] = dt.dt.dayofweek.fillna(3)
            df["month"] = dt.dt.month.fillna(6)
            feature_cols += ["hour", "day_of_week", "month"]
        except Exception:
            pass

    X = df[feature_cols].values.astype(np.float64)
    y = df["Global_active_power"].values.astype(np.float64)

    # Clip outliers at 99th percentile
    for i in range(X.shape[1]):
        upper = np.percentile(X[:, i], 99)
        X[:, i] = np.clip(X[:, i], None, upper)

    y = np.clip(y, 0, np.percentile(y, 99))

    print(f"Loaded {X.shape[0]} samples, {X.shape[1]} features")
    return X, y, feature_cols


def _generate_synthetic(data_dir: str, n_samples: int, random_state: int) -> pd.DataFrame:
    """Generate synthetic power consumption data."""
    rng = np.random.RandomState(random_state)
    n = n_samples

    # Realistic base patterns
    base_time = pd.date_range("2006-12-16", periods=n, freq="T")
    hour = base_time.hour + base_time.minute / 60
    day = base_time.dayofweek
    month = base_time.month

    # Power consumption varies by time of day and day of week
    peak_factor = np.where((hour >= 18) & (hour <= 22), 1.5, 1.0)
    night_factor = np.where((hour >= 0) & (hour <= 6), 0.4, 1.0)
    weekend_factor = np.where(day >= 5, 0.8, 1.0)
    season_factor = np.where(month.isin([12, 1, 6, 7]), 1.2, 1.0)

    base_power = 1.0 + 0.5 * rng.randn(n)
    global_active_power = base_power * peak_factor * night_factor * weekend_factor * season_factor

    global_reactive_power = global_active_power * (0.1 + 0.05 * rng.randn(n))
    voltage = 240 + 5 * rng.randn(n)
    global_intensity = global_active_power / 0.24 + 0.2 * rng.randn(n)
    sub1 = np.maximum(0, 0.3 * global_active_power + 0.2 * rng.randn(n))
    sub2 = np.maximum(0, 0.2 * global_active_power + 0.15 * rng.randn(n))
    sub3 = np.maximum(0, 0.25 * global_active_power + 0.1 * rng.randn(n))

    df = pd.DataFrame({
        "Datetime": base_time,
        "Global_active_power": global_active_power,
        "Global_reactive_power": global_reactive_power,
        "Voltage": voltage,
        "Global_intensity": global_intensity,
        "Sub_metering_1": sub1,
        "Sub_metering_2": sub2,
        "Sub_metering_3": sub3,
    })

    os.makedirs(os.path.join(data_dir, "raw"), exist_ok=True)
    # Don't save to disk to avoid clutter; keep in memory
    return df


def get_feature_names() -> list:
    return [
        "Global_reactive_power", "Voltage", "Global_intensity",
        "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
        "hour", "day_of_week", "month",
    ]
