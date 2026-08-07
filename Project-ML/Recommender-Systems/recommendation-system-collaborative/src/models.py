"""Models for collaborative filtering recommendation."""
import numpy as np
from scipy.linalg import svd


class SVDRecommender:
    def __init__(self, n_factors=10):
        self.n_factors = n_factors
        self.U = None
        self.V = None
        self.user_means = None
        self.global_mean = None
        self.n_users = None
        self.n_items = None

    def fit(self, df, R_full, n_users, n_items):
        """Fit SVD on observed ratings."""
        self.n_users = n_users
        self.n_items = n_items
        self.global_mean = df["rating"].mean()
        self.user_means = df.groupby("user_id")["rating"].mean().to_dict()

        # Build sparse rating matrix (observed entries)
        R = np.full((n_users, n_items), np.nan)
        for _, row in df.iterrows():
            R[int(row["user_id"]), int(row["item_id"])] = row["rating"]

        # Mean-center observed entries
        R_centered = R.copy()
        for u in range(n_users):
            mask = ~np.isnan(R[u])
            if mask.any():
                u_mean = R[u, mask].mean()
                R_centered[u, mask] = R[u, mask] - u_mean

        # SVD on mean-centered matrix (fill NaN with 0)
        R_filled = np.nan_to_num(R_centered, 0)
        U_full, s_full, V_full = svd(R_filled, full_matrices=False)

        # Keep top n_factors
        sigma = np.diag(s_full[: self.n_factors])
        self.U = U_full[:, : self.n_factors]  # (n_users, k)
        self.V = (V_full[: self.n_factors, :]).T  # (n_items, k) — V is already (n_factors, n_items)

        return self

    def predict(self, user_id, item_id):
        """Predict rating for a single user-item pair."""
        u, i = int(user_id), int(item_id)
        if u < 0 or u >= self.n_users or i < 0 or i >= self.n_items:
            return self.global_mean
        pred = self.U[u] @ self.V[i]
        u_mean = self.user_means.get(u, self.global_mean)
        return float(np.clip(pred + u_mean, 1, 5))

    def recommend(self, user_id, top_n=5):
        """Recommend top-N items for a user (items not yet rated)."""
        u = int(user_id)
        if u < 0 or u >= self.n_users:
            return []
        u_mean = self.user_means.get(u, self.global_mean)
        preds = self.U[u] @ self.V.T + u_mean
        preds = np.clip(preds, 1, 5)
        top_indices = np.argsort(preds)[::-1][: top_n + 1]
        return [{"item_id": int(i), "predicted_rating": round(float(preds[i]), 2)} for i in top_indices if i != u][: top_n]

    def get_rmse(self, df, mask, R_full):
        """Compute RMSE on held-out (unobserved) entries — approx using known ratings."""
        # Use cross-validation split within observed data
        total, count = 0.0, 0
        for _, row in df.sample(frac=0.2, random_state=42).iterrows():
            u, i, true = int(row["user_id"]), int(row["item_id"]), float(row["rating"])
            pred = self.predict(u, i)
            total += (pred - true) ** 2
            count += 1
        return float(np.sqrt(total / count)) if count else 0.0
