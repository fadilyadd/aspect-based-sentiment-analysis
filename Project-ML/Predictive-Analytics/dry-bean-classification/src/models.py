"""Models for dry bean classification."""
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler


def build_pipeline():
    scaler = StandardScaler()
    model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
    return scaler, model


def predict(scaler, model, X):
    X_scaled = scaler.transform(X)
    return model.predict(X_scaled)


def predict_proba(scaler, model, X):
    X_scaled = scaler.transform(X)
    return model.predict_proba(X_scaled)
