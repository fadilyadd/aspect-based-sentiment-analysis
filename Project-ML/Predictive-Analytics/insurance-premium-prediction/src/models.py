import joblib
from sklearn.linear_model import LinearRegression, Ridge


def build_linear(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def build_ridge(X_train, y_train):
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return model


def save_model(model, path):
    joblib.dump(model, path)


def load_model(path):
    return joblib.load(path)
