"""Model definitions for Crop Recommendation."""
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


def build_dt():
    return DecisionTreeClassifier(max_depth=10, random_state=42)


def build_rf():
    return RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)


def get_le():
    le = LabelEncoder()
    from .loader import CROP_TYPES
    le.fit(CROP_TYPES)
    return le
