"""
src/retriever.py — Top-K retrieval logic.
"""
from typing import Optional

from .vector_store import VectorStore
from .embedder import Embedder
from .types import RetrievedChunk
from .config import TOP_K, SIMILARITY_THRESHOLD


class Retriever:
    """
    Retrieve top-K relevant chunks from the vector store for a given query.

    Usage:
        retriever = Retriever(vector_store, top_k=5, similarity_threshold=0.3)
        results = retriever.retrieve("Bagaimana kebijakan cuti?", top_k=None)
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: Embedder,
        top_k: int = TOP_K,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
    ):
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve top-K chunks for a query.

        Args:
            query: Natural language question
            top_k: Override default top_k

        Returns:
            List of RetrievedChunk sorted by relevance descending
        """
        k = top_k if top_k is not None else self.top_k

        query_embedding = self.embedder.embed_single(query)

        results = self.vector_store.search(
            query_embedding=query_embedding.tolist(),
            k=k,
        )

        # Filter by similarity threshold
        filtered = [r for r in results if r.relevance_score >= self.similarity_threshold]

        return filtered
