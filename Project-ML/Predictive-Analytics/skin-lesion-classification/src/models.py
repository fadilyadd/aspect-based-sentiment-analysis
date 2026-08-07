import joblib
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


def build_svm(X_train, y_train):
    model = SVC(kernel="rbf", probability=True, random_state=42)
    model.fit(X_train, y_train)
    return model


def build_random_forest(X_train, y_train):
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model


def save_model(model, path):
    joblib.dump(model, path)


def load_model(path):
    return joblib.load(path)
