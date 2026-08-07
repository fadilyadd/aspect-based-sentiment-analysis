import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline


class IntentModel:
    def __init__(self):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=5000,
                min_df=1,
                max_df=0.95,
                sublinear_tf=True,
            )),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                min_samples_split=2,
                random_state=42,
                n_jobs=-1,
            )),
        ])
        self.classes_ = None

    def train(self, X, y):
        self.classes_ = np.unique(y)
        self.pipeline.fit(X, y)
        return self

    def predict(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return self.pipeline.predict(texts)

    def predict_proba(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return self.pipeline.predict_proba(texts)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            "pipeline": self.pipeline,
            "classes": self.classes_,
        }, path)

    def load(self, path):
        data = joblib.load(path)
        self.pipeline = data["pipeline"]
        self.classes_ = data["classes"]
        return self
