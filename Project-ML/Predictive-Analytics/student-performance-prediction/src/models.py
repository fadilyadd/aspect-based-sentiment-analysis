"""Models for student performance prediction."""
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


def create_decision_tree():
    return DecisionTreeClassifier(random_state=42)


def create_random_forest():
    return RandomForestClassifier(n_estimators=100, random_state=42)
