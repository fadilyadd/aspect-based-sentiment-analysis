import os
import joblib
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class SummarizerModel:
    def __init__(self, top_k=3):
        self.top_k = top_k
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            min_df=1,
            max_df=0.95,
            stop_words="english",
            sublinear_tf=True,
        )
        self._fitted = False

    def _tokenize(self, text):
        """Split text into sentences."""
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s.strip() for s in sentences if len(s.strip()) > 10]

    def _score_sentences(self, sentences, text):
        """Score each sentence by its average TF-IDF word score."""
        if len(sentences) <= self.top_k:
            return sentences

        tfidf_matrix = self.vectorizer.fit_transform(sentences + [text])
        vocab = self.vectorizer.get_feature_names_out()

        sentence_scores = []
        for i in range(len(sentences)):
            scores = tfidf_matrix[i].toarray().flatten()
            top_indices = scores.argsort()[-5:][::-1]
            sentence_scores.append(scores[top_indices].mean())

        scored = list(zip(sentence_scores, sentences))
        scored.sort(reverse=True)
        top_sentences = [s for _, s in scored[:self.top_k]]

        # Preserve original order among top-k
        original_order = {s: i for i, s in enumerate(sentences)}
        top_sentences.sort(key=lambda s: original_order.get(s, 999))
        return top_sentences

    def summarize(self, text):
        """Return extractive summary of top-K sentences."""
        sentences = self._tokenize(text)
        if not sentences:
            return [text] if text else []
        top = self._score_sentences(sentences, text)
        return top

    def train(self, texts, sentence_lists):
        """Fit the vectorizer on all texts (unsupervised)."""
        self.vectorizer.fit(texts)
        self._fitted = True
        return self

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            "vectorizer": self.vectorizer,
            "top_k": self.top_k,
            "fitted": self._fitted,
        }, path)

    def load(self, path):
        data = joblib.load(path)
        self.vectorizer = data["vectorizer"]
        self.top_k = data["top_k"]
        self._fitted = data.get("fitted", False)
        return self
