import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data():
    np.random.seed(42)
    n = 1000
    stock1_return = np.random.normal(0.001, 0.05, n)
    stock2_return = np.random.normal(0.0005, 0.03, n)
    stock3_return = np.random.normal(0.002, 0.07, n)
    portfolio_value = np.random.uniform(10000, 500000, n)
    beta = np.random.uniform(0.5, 2.0, n)
    sharpe_ratio = np.random.uniform(-1, 3, n)
    volatility = np.random.uniform(0.05, 0.5, n)

    # High risk: high volatility + low sharpe + high beta
    risk_score = (volatility * 2 + (1 - (sharpe_ratio + 1) / 4) + beta * 0.3)
    label = np.where(risk_score > 2.0, "high", "low")

    df = pd.DataFrame({
        "stock1_return": stock1_return, "stock2_return": stock2_return,
        "stock3_return": stock3_return, "portfolio_value": portfolio_value,
        "beta": beta, "sharpe_ratio": sharpe_ratio, "volatility": volatility,
        "risk_alert": label
    })
    return df


def get_features_target(df):
    X = df.drop("risk_alert", axis=1)
    y = df["risk_alert"]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def get_feature_cols():
    return ["stock1_return", "stock2_return", "stock3_return", "portfolio_value",
            "beta", "sharpe_ratio", "volatility"]
