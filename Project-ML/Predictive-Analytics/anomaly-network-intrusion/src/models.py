"""Model definitions for Network Intrusion Anomaly Detection."""
from sklearn.ensemble import IsolationForest, RandomForestClassifier


def build_iforest():
    return IsolationForest(n_estimators=100, contamination=0.3, random_state=42)


def build_rf():
    return RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
