"""Data loader for Real Estate Price Prediction."""
import numpy as np
import pandas as pd
import os


def _generate_synthetic():
    """Generate synthetic real estate dataset."""
    np.random.seed(42)
    n = 5000

    df = pd.DataFrame()

    # Area: 500 - 6000 sq ft
    df['area_sqft'] = np.random.lognormal(7.8, 0.5, n).clip(500, 6000).astype(int)

    # Bedrooms: 1-6
    df['bedrooms'] = np.random.choice([1, 2, 3, 4, 5, 6], n, p=[0.05, 0.15, 0.30, 0.30, 0.12, 0.08])

    # Bathrooms: 1-5
    df['bathrooms'] = np.random.choice([1, 2, 3, 4, 5], n, p=[0.10, 0.30, 0.35, 0.15, 0.10])

    # Location score: 1-10
    df['location_score'] = np.random.beta(4, 3, n) * 9 + 1

    # Age: 0-80 years
    df['age_years'] = np.random.exponential(15, n).clip(0, 80).astype(int)
    df['year_built'] = 2024 - df['age_years']

    # Garage spaces: 0-4
    df['garage_spaces'] = np.random.choice([0, 1, 2, 3, 4], n, p=[0.15, 0.30, 0.35, 0.12, 0.08])

    # Pool: 0 or 1
    df['pool'] = (np.random.random(n) < 0.20).astype(int)

    # Basement: 0 or 1
    df['basement'] = (np.random.random(n) < 0.35).astype(int)

    # Lot size: 0.1 - 5 acres
    df['lot_size'] = np.random.lognormal(0.0, 0.7, n).clip(0.1, 5)

    # Stories: 1-3
    df['stories'] = np.random.choice([1, 2, 3], n, p=[0.45, 0.40, 0.15])

    # Heating type: 0=gas, 1=electric, 2=heat_pump
    df['heating_type'] = np.random.choice([0, 1, 2], n, p=[0.50, 0.30, 0.20])

    # Cooling type: 0=central, 1=window, 2=none
    df['cooling_type'] = np.random.choice([0, 1, 2], n, p=[0.60, 0.25, 0.15])

    # Price generation: base on area, location, features
    base_price = (
        df['area_sqft'] * 150 +
        df['location_score'] * 15000 +
        df['bedrooms'] * 8000 +
        df['bathrooms'] * 12000 +
        df['garage_spaces'] * 5000 +
        df['pool'] * 25000 +
        df['basement'] * 20000 +
        (2024 - df['year_built']).clip(0, 100) * -200 +
        df['lot_size'] * 10000 +
        df['stories'] * 5000
    )
    
    # Add noise and transform
    noise = np.random.normal(0, 20000, n)
    df['price'] = (base_price + noise).clip(50000, 2000000).astype(int)

    return df


def load_data():
    """Load or generate real estate dataset.
    
    Returns:
        X: DataFrame of features
        y: Series of target (price)
        feature_names: list of feature names
    """
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'dataset.csv')
    
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        df = _generate_synthetic()
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        df.to_csv(data_path, index=False)

    target_col = 'price'
    feature_names = [c for c in df.columns if c != target_col]
    
    X = df[feature_names]
    y = df[target_col]

    return X, y, feature_names
