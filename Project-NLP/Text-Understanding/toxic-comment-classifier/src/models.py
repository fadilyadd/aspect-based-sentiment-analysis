from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression


def build_pipeline():
    """Build the TF-IDF + Logistic Regression classification pipeline."""
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(2, 6),
            max_features=8000,
            min_df=1,
            sublinear_tf=True,
            strip_accents='unicode',
        )),
        ('clf', LogisticRegression(
            C=1.0,
            class_weight='balanced',
            max_iter=1000,
            random_state=42,
            n_jobs=-1,
        )),
    ])
    return pipeline


def get_model_name():
    return "toxic-comment-classifier"
