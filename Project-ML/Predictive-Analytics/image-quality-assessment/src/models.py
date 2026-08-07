"""Models for image quality assessment."""
from sklearn.ensemble import RandomForestRegressor


def create_random_forest():
    return RandomForestRegressor(n_estimators=100, random_state=42)
