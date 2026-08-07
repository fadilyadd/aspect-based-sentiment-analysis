import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data():
    np.random.seed(42)
    n = 1000
    age = np.random.randint(18, 65, n)
    sex = np.random.choice(["male", "female"], n)
    bmi = np.random.normal(30, 8, n)
    children = np.random.randint(0, 5, n)
    smoker = np.random.choice(["yes", "no"], n)
    region = np.random.choice(["northeast", "northwest", "southeast", "southwest"], n)

    charges = (
        300 + age * 200 + np.where(sex == "male", 200, 0) +
        bmi * 100 + children * 300 +
        np.where(smoker == "yes", 8000, 0) +
        np.random.normal(0, 1000, n)
    )

    df = pd.DataFrame({
        "age": age, "sex": sex, "bmi": bmi, "children": children,
        "smoker": smoker, "region": region, "charges": charges
    })
    return df


def get_features_target(df):
    X = df.drop("charges", axis=1)
    y = df["charges"]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def get_categorical_cols():
    return ["sex", "smoker", "region"]


def get_numerical_cols():
    return ["age", "bmi", "children"]
