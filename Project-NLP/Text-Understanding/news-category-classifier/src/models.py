"""
TF-IDF + LightGBM multi-class classifier for news category classification.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

try:
    from lightgbm import LGBMClassifier
    _HAS_LGBM = True
except ImportError:
    _HAS_LGBM = False


class TextClassifier:
    """TF-IDF + LightGBM multi-class news category classifier."""

    def __init__(self):
        if not _HAS_LGBM:
            raise ImportError(
                "lightgbm is required. Install with: pip install lightgbm"
            )
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                max_features=8000,
                ngram_range=(1, 2),
                sublinear_tf=True,
                stop_words='english'
            )),
            ('clf', LGBMClassifier(
                n_estimators=300,
                max_depth=30,
                num_leaves=64,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
                class_weight='balanced'
            ))
        ])

    def train(self, X_train, y_train):
        self.pipeline.fit(X_train, y_train)

    def predict(self, X):
        return self.pipeline.predict(X)

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)

    def predict_single(self, text):
        pred = self.pipeline.predict([text])[0]
        proba = self.pipeline.predict_proba([text])[0]
        classes = list(self.pipeline.classes_)
        confidence = float(max(proba))
        return pred, confidence, dict(zip(classes, proba))
