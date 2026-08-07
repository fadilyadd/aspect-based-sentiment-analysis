"""Models for abalone age classification."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


def build_pipeline():
    scaler = StandardScaler()
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    return scaler, model


def predict(scaler, model, X):
    X_scaled = scaler.transform(X)
    return model.predict(X_scaled)


def predict_proba(scaler, model, X):
    X_scaled = scaler.transform(X)
    return model.predict_proba(X_scaled)
