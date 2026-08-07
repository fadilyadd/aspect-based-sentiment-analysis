"""
src/embedder.py — Generate sentence embeddings using sentence-transformers.
Falls back to TF-IDF if transformers unavailable.
"""
from typing import Optional
import numpy as np

from .config import EMBEDDING_MODEL


class Embedder:
    """
    Generate embeddings for text using sentence-transformers.
    Falls back to TF-IDF when the model is unavailable.

    Usage:
        embedder = Embedder()
        embedder.load()
        vectors = embedder.embed(["text1", "text2"])
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model_name = model_name
        self.model: Optional[object] = None
        self._use_fallback = False
        self._tfidf_vectorizer = None

    def load(self):
        """Load the embedding model."""
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            self.model.max_seq_length = 256
            self._use_fallback = False
            print(f"[Embedder] Loaded sentence-transformers: {self.model_name}")
        except ImportError:
            print("[Embedder] sentence-transformers not found, using TF-IDF fallback")
            self._use_fallback = True

    def embed(self, texts: list[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.

        Returns:
            numpy array of shape (n, embedding_dim)
        """
        if not texts:
            return np.array([])

        if self._use_fallback or self.model is None:
            return self._tfidf_embed(texts)

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embeddings

    def embed_single(self, text: str) -> np.ndarray:
        """Embed a single text."""
        return self.embed([text])[0]

    def _tfidf_embed(self, texts: list[str]) -> np.ndarray:
        """TF-IDF fallback when sentence-transformers unavailable."""
        from sklearn.feature_extraction.text import TfidfVectorizer

        if self._tfidf_vectorizer is None:
            self._tfidf_vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=256,
                stop_words="english",
            )
            self._tfidf_vectorizer.fit(texts)

        vectors = self._tfidf_vectorizer.transform(texts)
        norms = np.linalg.norm(vectors.toarray(), axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return vectors.toarray() / norms
