import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data():
    np.random.seed(42)
    n = 500
    tempo = np.random.uniform(60, 180, n)
    energy = np.random.uniform(0, 1, n)
    loudness = np.random.uniform(-60, 0, n)
    valence = np.random.uniform(0, 1, n)
    danceability = np.random.uniform(0, 1, n)
    acousticness = np.random.uniform(0, 1, n)
    instrumentalness = np.random.uniform(0, 1, n)
    speechiness = np.random.uniform(0, 1, n)

    label = []
    for t, e, v, d, ac in zip(tempo, energy, valence, danceability, acousticness):
        if e > 0.7 and v > 0.6 and d > 0.6:
            label.append("happy")
        elif e < 0.3 and v < 0.3 and ac < 0.5:
            label.append("sad")
        elif e > 0.7 and v < 0.3 and t > 130:
            label.append("angry")
        elif e < 0.4 and ac > 0.5 and d < 0.4:
            label.append("relaxed")
        else:
            label.append("anxious")

    df = pd.DataFrame({
        "tempo": tempo, "energy": energy, "loudness": loudness,
        "valence": valence, "danceability": danceability,
        "acousticness": acousticness, "instrumentalness": instrumentalness,
        "speechiness": speechiness, "mood": label
    })
    return df


def get_features_target(df):
    X = df.drop("mood", axis=1)
    y = df["mood"]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def get_feature_cols():
    return ["tempo", "energy", "loudness", "valence", "danceability",
            "acousticness", "instrumentalness", "speechiness"]
