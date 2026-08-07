"""Data loader: synthetic collaborative filtering rating data."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def load_data(seed=42):
    """Generate 100x100 user-item rating matrix (sparse, ratings 1-5)."""
    rng = np.random.default_rng(seed)
    n_users, n_items = 100, 100

    # True latent factors (10-dimensional)
    U = rng.normal(0, 1, (n_users, 10))
    V = rng.normal(0, 1, (n_items, 10))

    # Full rating matrix
    R_full = U @ V.T + rng.normal(0, 0.5, (n_users, n_items))
    R_full = np.clip(np.round(R_full + 3), 1, 5)

    # Make sparse (~30% observed)
    mask = rng.choice([True, False], size=(n_users, n_items), p=[0.3, 0.7])

    df_data = []
    for u in range(n_users):
        for i in range(n_items):
            if mask[u, i]:
                df_data.append({"user_id": u, "item_id": i, "rating": int(R_full[u, i])})

    df = pd.DataFrame(df_data)

    # Full matrix for evaluation (ground truth)
    R_full_df = pd.DataFrame(R_full, index=range(n_users), columns=range(n_items))

    return df, R_full_df, mask, U, V, n_users, n_items
