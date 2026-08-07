"""Data loader for music recommendation dataset."""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_data(data_dir: str = "data", n_users: int = 1000, n_songs: int = 5000,
              n_interactions: int = 50000, random_state: int = 42) -> dict:
    """
    Load or generate a music interaction dataset.

    Uses a user-song interaction matrix approach. If the dataset is not found,
    generates synthetic data inspired by the Million Song Dataset schema.

    Returns:
        dict with keys: df (interactions), user_ids, song_ids, song_features,
        user_encoder, song_encoder, feature_names
    """
    csv_path = os.path.join(data_dir, "music_interactions.csv")

    if os.path.exists(csv_path):
        print(f"Loading data from {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        print(f"Dataset not found at {csv_path}, generating synthetic data...")
        df = _generate_synthetic(data_dir, n_users, n_songs, n_interactions, random_state)

    # Encode users and songs
    user_encoder = LabelEncoder()
    song_encoder = LabelEncoder()

    df["user_idx"] = user_encoder.fit_transform(df["user_id"])
    df["song_idx"] = song_encoder.fit_transform(df["song_id"])

    # Build user-item matrix for collaborative filtering
    n_users_enc = df["user_idx"].max() + 1
    n_songs_enc = df["song_idx"].max() + 1

    # Song feature matrix (aggregate from interactions)
    # Use mean/std play_count and duration per song as content features
    song_agg = df.groupby("song_id").agg(
        mean_play_count=("play_count", "mean"),
        std_play_count=("play_count", "std"),
        mean_duration=("duration", "mean"),
        interaction_count=("user_id", "count"),
    ).reset_index()
    song_agg["std_play_count"] = song_agg["std_play_count"].fillna(0)

    # Merge song features back
    song_features = pd.merge(
        pd.DataFrame({"song_id": song_encoder.classes_}),
        song_agg,
        on="song_id",
        how="left"
    ).fillna(0)

    song_feature_matrix = song_features[[
        "mean_play_count", "std_play_count", "mean_duration", "interaction_count"
    ]].values.astype(np.float64)

    # Clip outliers
    for i in range(song_feature_matrix.shape[1]):
        upper = np.percentile(song_feature_matrix[:, i], 99)
        song_feature_matrix[:, i] = np.clip(song_feature_matrix[:, i], None, upper)

    # Normalize song features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    song_feature_matrix_scaled = scaler.fit_transform(song_feature_matrix)

    # Also add artist popularity features
    artist_popularity = df.groupby("artist_name").agg(
        artist_plays=("play_count", "sum"),
        artist_songs=("song_id", "nunique"),
        artist_interactions=("user_id", "count"),
    ).reset_index()
    artist_popularity["artist_idx"] = artist_popularity["artist_name"].map(
        dict(zip(artist_popularity["artist_name"], range(len(artist_popularity))))
    )

    print(f"Loaded {df.shape[0]} interactions, {len(user_encoder.classes_)} users, "
          f"{len(song_encoder.classes_)} songs")

    return {
        "df": df,
        "user_ids": user_encoder.classes_,
        "song_ids": song_encoder.classes_,
        "song_features": song_feature_matrix,
        "song_features_scaled": song_feature_matrix_scaled,
        "scaler": scaler,
        "n_users": n_users_enc,
        "n_songs": n_songs_enc,
        "user_encoder": user_encoder,
        "song_encoder": song_encoder,
        "artist_popularity": artist_popularity,
        "feature_names": ["mean_play_count", "std_play_count", "mean_duration", "interaction_count"],
    }


def _generate_synthetic(data_dir: str, n_users: int, n_songs: int,
                         n_interactions: int, random_state: int) -> pd.DataFrame:
    """Generate synthetic music interaction data."""
    rng = np.random.RandomState(random_state)

    artists = [f"Artist_{i}" for i in range(n_songs // 10)]
    titles = [f"song_{i}" for i in range(n_songs)]

    song_artist = {f"song_{i}": rng.choice(artists) for i in range(n_songs)}

    user_ids = [f"user_{i}" for i in range(n_users)]
    song_ids = [f"song_{i}" for i in range(n_songs)]

    # Sample interactions with bias (popularity skew)
    song_popularity = rng.exponential(1, size=n_songs)
    song_popularity /= song_popularity.sum()
    song_sample = rng.choice(n_songs, size=n_interactions, p=song_popularity)

    interaction_user = rng.choice(user_ids, size=n_interactions)
    interaction_song = [song_ids[i] for i in song_sample]

    # Duration: 60-420 seconds
    durations = rng.uniform(60, 420, size=n_interactions)

    # Play count: 1-100 with some heavy listeners
    play_counts = rng.exponential(5, size=n_interactions).astype(int) + 1
    play_counts = np.clip(play_counts, 1, 500)

    # Like (binary): based on play count + randomness
    like_prob = np.minimum(1.0, play_counts / 20 + rng.uniform(0, 0.2, size=n_interactions))
    likes = (rng.random(n_interactions) < like_prob).astype(int)

    rows = []
    for i in range(n_interactions):
        sid = interaction_song[i]
        rows.append({
            "user_id": interaction_user[i],
            "song_id": sid,
            "artist_name": song_artist[sid],
            "title": sid,
            "play_count": play_counts[i],
            "duration": durations[i],
            "like": likes[i],
        })

    df = pd.DataFrame(rows)
    return df


def get_feature_names() -> list:
    return ["mean_play_count", "std_play_count", "mean_duration", "interaction_count"]
