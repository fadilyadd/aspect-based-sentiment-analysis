import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data():
    np.random.seed(42)
    n = 500
    asymmetry_score = np.random.uniform(0, 1, n)
    border_irregularity = np.random.uniform(0, 1, n)
    color_variation = np.random.uniform(0, 1, n)
    diameter = np.random.uniform(1, 30, n)
    evolution = np.random.randint(0, 2, n)

    # Labels based on feature thresholds
    label = []
    for a, b, c, d, e in zip(asymmetry_score, border_irregularity, color_variation, diameter, evolution):
        if a > 0.6 or b > 0.7 or c > 0.5 or d > 15 or e == 1:
            if a > 0.8 or d > 20:
                label.append("malignant")
            else:
                label.append("premalignant")
        else:
            label.append("benign")

    df = pd.DataFrame({
        "asymmetry_score": asymmetry_score,
        "border_irregularity": border_irregularity,
        "color_variation": color_variation,
        "diameter": diameter,
        "evolution": evolution,
        "lesion_type": label
    })
    return df


def get_features_target(df):
    X = df.drop("lesion_type", axis=1)
    y = df["lesion_type"]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def get_feature_cols():
    return ["asymmetry_score", "border_irregularity", "color_variation", "diameter", "evolution"]
