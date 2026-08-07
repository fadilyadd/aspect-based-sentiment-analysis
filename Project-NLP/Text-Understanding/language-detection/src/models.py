from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from lightgbm import LGBMClassifier


def build_pipeline(label_encoder=None):
    """Build the TF-IDF + LightGBM multi-class classification pipeline."""
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(2, 5),
            max_features=5000,
            min_df=1,
            sublinear_tf=True,
        )),
        ('clf', LGBMClassifier(
            n_estimators=300,
            num_leaves=31,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )),
    ])
    return pipeline


def get_model_name():
    return "language-detection"
