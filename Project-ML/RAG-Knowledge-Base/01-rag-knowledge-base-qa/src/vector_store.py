"""
src/vector_store.py — ChromaDB client for storing and searching embeddings.
"""
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from .config import CHROMA_DIR, CHROMA_COLLECTION_NAME
from .types import Chunk, RetrievedChunk
from .embedder import Embedder


class VectorStore:
    """
    ChromaDB-backed vector store for document chunks.

    Usage:
        vector_store = VectorStore(embedder)
        vector_store.add_chunks(chunks)
        results = vector_store.search(query_embedding, k=5)
    """

    def __init__(self, embedder: Embedder, persist_dir: str = str(CHROMA_DIR)):
        self.embedder = embedder
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = CHROMA_COLLECTION_NAME

        self._client: Optional[chromadb.PersistentClient] = None
        self._collection = None

    def _get_collection(self):
        """Lazy initialization of ChromaDB client and collection."""
        if self._client is None:
            self._client = chromadb.PersistentClient(
                path=str(self.persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Knowledge base RAG chunks"},
            )
        return self._collection

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Add chunks to the vector store."""
        if not chunks:
            return 0

        collection = self._get_collection()

        texts = [c.content for c in chunks]
        embeddings = self.embedder.embed(texts)

        ids = [c.id for c in chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "doc_title": c.doc_title,
                "chunk_index": c.chunk_index,
                "total_chunks": c.total_chunks,
            }
            for c in chunks
        ]

        collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas,
        )

        print(f"[VectorStore] Added {len(chunks)} chunks to collection '{self.collection_name}'")
        return len(chunks)

    def search(self, query_embedding: list[float], k: int = 5) -> list[RetrievedChunk]:
        """Search for top-K similar chunks."""
        collection = self._get_collection()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        retrieved: list[RetrievedChunk] = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                metadata = results["metadatas"][0][i]
                distance = results["distances"][0][i]
                # Convert distance to similarity (ChromaDB uses L2 by default)
                similarity = 1.0 / (1.0 + distance)

                chunk = Chunk(
                    id=results["ids"][0][i],
                    doc_id=metadata["doc_id"],
                    doc_title=metadata["doc_title"],
                    content=doc,
                    chunk_index=metadata["chunk_index"],
                    total_chunks=metadata["total_chunks"],
                )
                retrieved.append(RetrievedChunk(chunk=chunk, relevance_score=similarity))

        return retrieved

    def save(self, path: str):
        """Save is automatic via ChromaDB persistent client."""
        print(f"[VectorStore] ChromaDB auto-persisted to {self.persist_dir}")

    def load(self, path: str) -> bool:
        """Load from disk. Always succeeds with persistent client."""
        self.persist_dir = Path(path)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        _ = self._get_collection()
        count = self._collection.count()
        print(f"[VectorStore] Loaded collection '{self.collection_name}' with {count} chunks")
        return True

    def count(self) -> int:
        """Return number of chunks in the collection."""
        collection = self._get_collection()
        return collection.count()

    def clear(self):
        """Delete all chunks from the collection."""
        collection = self._get_collection()
        collection.delete(where={})
        print(f"[VectorStore] Cleared collection '{self.collection_name}'")

    def __len__(self):
        return self.count()
