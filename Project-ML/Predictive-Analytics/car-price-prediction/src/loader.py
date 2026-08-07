import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data():
    np.random.seed(42)
    n = 500
    year = np.random.randint(2000, 2025, n)
    mileage = np.random.randint(1000, 200000, n)
    engine_size = np.random.choice([1.0, 1.4, 1.6, 2.0, 2.5, 3.0], n)
    horsepower = np.random.randint(60, 400, n)
    fuel_type = np.random.choice(["petrol", "diesel", "electric", "hybrid"], n)
    gearbox = np.random.choice(["manual", "automatic"], n)
    brand = np.random.choice(["toyota", "honda", "ford", "bmw", "mercedes", "audi", "vauxhall"], n)

    price = (
        5000 + (2024 - year) * 800 - mileage * 0.05 +
        engine_size * 1500 + horsepower * 30 +
        np.where(fuel_type == "electric", 3000, 0) +
        np.where(gearbox == "automatic", 1500, 0) +
        np.where(np.isin(brand, ["bmw", "mercedes", "audi"]), 5000, 0) +
        np.random.normal(0, 500, n)
    )

    df = pd.DataFrame({
        "year": year, "mileage": mileage, "engine_size": engine_size,
        "horsepower": horsepower, "fuel_type": fuel_type,
        "gearbox": gearbox, "brand": brand, "price": price
    })
    return df


def get_features_target(df):
    X = df.drop("price", axis=1)
    y = df["price"]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def get_categorical_cols():
    return ["fuel_type", "gearbox", "brand"]


def get_numerical_cols():
    return ["year", "mileage", "engine_size", "horsepower"]
