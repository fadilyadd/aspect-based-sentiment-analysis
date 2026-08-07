from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def build_preprocessor():
    return StandardScaler()


def build_pipeline(preprocessor, model):
    return Pipeline([("pre", preprocessor), ("model", model)])
