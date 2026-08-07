"""Model definitions for Customer Churn (Telecom)."""
from sklearn.ensemble import GradientBoostingClassifier


def build_gb():
    return GradientBoostingClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
