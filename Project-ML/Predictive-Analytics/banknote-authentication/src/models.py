"""Models for banknote authentication."""
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def build_pipeline():
    scaler = StandardScaler()
    lr = LogisticRegression(random_state=42, max_iter=500)
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model = VotingClassifier(
        estimators=[('lr', lr), ('rf', rf)],
        voting='soft'
    )
    return scaler, model


def predict(scaler, model, X):
    X_scaled = scaler.transform(X)
    return model.predict(X_scaled)


def predict_proba(scaler, model, X):
    X_scaled = scaler.transform(X)
    return model.predict_proba(X_scaled)[:, 1]
