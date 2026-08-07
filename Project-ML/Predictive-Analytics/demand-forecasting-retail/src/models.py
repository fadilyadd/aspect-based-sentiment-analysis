"""Models for demand forecasting."""
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


def create_linear_regression():
    return LinearRegression()


def create_random_forest():
    return RandomForestRegressor(n_estimators=100, random_state=42)
