"""Model definitions for Electricity Price Forecasting."""
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


def build_lr():
    return LinearRegression()


def build_rf():
    return RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
