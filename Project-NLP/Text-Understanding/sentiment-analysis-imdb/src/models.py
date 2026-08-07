"""
TF-IDF + Logistic Regression text classifier for IMDB sentiment analysis.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


class TextClassifier:
    """TF-IDF + Logistic Regression sentiment classifier."""

    def __init__(self):
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                sublinear_tf=True,
                stop_words='english'
            )),
            ('clf', LogisticRegression(
                max_iter=1000,
                random_state=42,
                solver='lbfgs',
                C=1.0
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
        classes = self.pipeline.classes_
        confidence = float(max(proba))
        return pred, confidence, dict(zip(classes, proba))
